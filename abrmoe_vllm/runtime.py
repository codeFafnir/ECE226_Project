"""ABR-MoE serving runtime (no vLLM imports): plane pools, routing telemetry, controller, MoE apply.

P0 of every expert is permanently GPU-resident; P1/P2 live in budgeted slot pools fed from the
memmapped bank (host tier = OS page cache). Controller decisions run between engine steps and are
applied synchronously by StreamExecutor; copies are small and bounded by bandwidth * slack.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, Field

from abrmoe.kernels.dequant import (
    dequant_rows_prefix,
    dequant_rows_prefix_triton,
    triton_available,
)
from abrmoe.kernels.nested_moe import rotated_nested_moe_reference
from abrmoe.policy.baselines import decide_hobbit, decide_lru_fixed4
from abrmoe.policy.bandwidth import BwSample, harmonic_mean_bw
from abrmoe.policy.controller import decide, update_queues
from abrmoe.policy.types import (
    Action,
    ControllerParams,
    DemotePlane,
    ExpertState,
    FetchPlane,
    Observation,
    SkipExpert,
)
from abrmoe.quant.bank import NUM_PLANES, PlaneBank, layer_signs
from abrmoe.store.overlap import OverlapBuffer
from abrmoe.store.plane_pools import MultiPlanePools, PlaneSlotPool
from abrmoe.store.prefill import hit_miss_split
from abrmoe.stream.executor import StreamExecutor

Policy = Literal["abr", "lru_fixed", "hobbit", "static"]


class AbrConfig(BaseModel):
    bank_dir: str
    policy: Policy
    static_rung: int = Field(ge=1, le=NUM_PLANES)
    p1_slots: int = Field(ge=1)
    p2_slots: int = Field(ge=1)
    layers_per_step: int = Field(ge=1)
    ema_alpha: float
    v: float
    hysteresis: float
    tau_slo_s: float
    slack_s: float
    pcie_bw_bytes_s: float
    disk_bw_bytes_s: float
    b_soft_frac: float
    dequant_chunk: int = Field(ge=1)
    stats_path: str
    stats_every_steps: int = Field(ge=1)

    model_config = {"frozen": True}


def _policy_fn(name: Policy) -> Callable[[Observation, ControllerParams], list[Action]] | None:
    return {"abr": decide, "lru_fixed": decide_lru_fixed4, "hobbit": decide_hobbit, "static": None}[name]


class AbrRuntime:
    def __init__(self, cfg: AbrConfig, device: torch.device, dtype: torch.dtype) -> None:
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        bank_dir = Path(cfg.bank_dir)
        self.bank = PlaneBank.open(bank_dir, "c")
        self.meta = self.bank.meta
        self.layout = self.meta.layout
        n_l, n_e, rb = self.meta.num_layers, self.meta.num_experts, self.meta.row_bytes
        self.epsilon = torch.load(bank_dir / "epsilon.pt")  # [L, E, 4]
        self.pools = MultiPlanePools.create(n_l, n_e, [n_l * n_e, cfg.p1_slots, cfg.p2_slots], rb, device)
        self._load_p0()
        host = [torch.from_numpy(m) for m in self.bank.maps]
        self.executor = StreamExecutor(
            pools=self.pools, host_banks=host, disk_stores=[None] * NUM_PLANES, kv=None,
            pcie_bw_bytes_s=cfg.pcie_bw_bytes_s, disk_bw_bytes_s=cfg.disk_bw_bytes_s,
        )
        self.signs = [layer_signs(self.meta, li, device) for li in range(n_l)]
        self.hits_ema = torch.full((n_l, n_e), 1.0 / n_e, device=device)
        self.gate2_ema = torch.zeros(n_l, n_e, device=device)
        self.hits_acc = torch.zeros(n_l, n_e, device=device)
        self.gate2_acc = torch.zeros(n_l, n_e, device=device)
        self.step = 0
        self.q_m = 0.0
        self.q_s = 0.0
        self.bw_samples: list[BwSample] = []
        self.policy = _policy_fn(cfg.policy)
        self.params = ControllerParams(
            v=cfg.v, hysteresis=cfg.hysteresis, tau_slo=cfg.tau_slo_s, gamma_importance=0.9,
            sink_tokens=4, recent_window_tokens=128, page_tokens=16, max_rung=NUM_PLANES,
        )
        self.actions_total = 0
        self.skipped_p0_actions = 0
        self.apply_seconds = 0.0
        self.overlap = OverlapBuffer(device)
        if cfg.policy == "static":
            self.force_rung(cfg.static_rung)

    # ---- state -------------------------------------------------------------------------
    def _load_p0(self) -> None:
        n_e = self.meta.num_experts
        pool = self.pools.pools[0]
        for li in range(self.meta.num_layers):
            rows = self.bank.read_layer(li, 0)
            pool.bank[li * n_e : (li + 1) * n_e] = rows.to(self.device)
            pool.slot_for_id[li] = torch.arange(li * n_e, (li + 1) * n_e, dtype=torch.int32, device=self.device)
        pool.id_of_slot[:] = torch.arange(pool.cache_size, dtype=torch.int32, device=self.device)
        pool.usage[:] = 1 << 40  # P0 slots are never evicted

    def force_rung(self, rung: int) -> None:
        """Make planes 1..rung-1 resident for every expert (needs enough slots)."""
        n_l, n_e = self.meta.num_layers, self.meta.num_experts
        for plane in range(1, rung):
            pool = self.pools.pools[plane]
            if pool.cache_size < n_l * n_e:
                raise ValueError(f"plane {plane} pool {pool.cache_size} < {n_l * n_e} rows for rung {rung}")
            for li in range(n_l):
                for e in range(n_e):
                    self.executor.apply([FetchPlane(layer_id=li, expert_id=e, plane=plane, source="host")])

    def layer_rung(self, layer: int) -> torch.Tensor:
        resident = torch.stack([(p.slot_for_id[layer] >= 0) for p in self.pools.pools]).to(torch.int32)
        return resident.cumprod(dim=0).sum(dim=0)

    def rung_histogram(self) -> dict[int, int]:
        r = self.pools.rung
        return {k: int((r == k).sum()) for k in range(1, NUM_PLANES + 1)}

    # ---- hot path ----------------------------------------------------------------------
    @torch.no_grad()
    def apply_layer(
        self, layer: int, x: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor
    ) -> torch.Tensor:
        n_e = self.meta.num_experts
        ids = topk_ids.long()
        self.hits_acc[layer] += torch.bincount(ids.flatten(), minlength=n_e).float()
        self.gate2_acc[layer] += torch.bincount(
            ids.flatten(), weights=topk_w.float().pow(2).flatten(), minlength=n_e
        )
        active = torch.unique(ids)
        self._consume_prefetch(layer)
        if self.policy is not None:
            self._pull_next(layer, active)
        self._prefetch_next(layer)
        rung_all = self.layer_rung(layer)
        sh, si = self.signs[layer]
        out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        dq = dequant_rows_prefix_triton if triton_available() and x.is_cuda else dequant_rows_prefix
        for s in range(0, active.numel(), self.cfg.dequant_chunk):
            chunk = active[s : s + self.cfg.dequant_chunk]
            rungs = rung_all[chunk]
            rows = [self._plane_rows(layer, p, chunk) for p in range(NUM_PLANES)]
            gu, dn = dq(self.layout, rows, rungs, self.dtype)
            local = torch.full((n_e,), -1, dtype=torch.long, device=x.device)
            local[chunk] = torch.arange(chunk.numel(), device=x.device)
            out += rotated_nested_moe_reference(
                x, local[ids], topk_w, gu, dn, sh, si, self.meta.input_block, self.meta.input_block
            ).float()
        used = self.pools.pools[1].usage, self.pools.pools[2].usage
        for p, usage in zip((1, 2), used):
            slots = self.pools.pools[p].slot_for_id[layer, active]
            hit = slots[slots >= 0].long()
            usage[hit] = self.pools.pools[p].step
        return out.to(x.dtype)

    def _plane_rows(self, layer: int, plane: int, experts: torch.Tensor) -> torch.Tensor:
        pool = self.pools.pools[plane]
        slots = pool.slot_for_id[layer, experts.long()]
        present = slots >= 0
        rows = torch.zeros((experts.shape[0], pool.row_bytes), dtype=torch.uint8, device=pool.bank.device)
        if bool(present.any()):
            rows[present] = pool.bank[slots[present].long()]
        return rows

    def _consume_prefetch(self, layer: int) -> None:
        kind = self.overlap.wait(layer, layer)
        n = self.overlap.counts[layer % 2]
        if kind == "hit":
            self.executor.stats.prefetch_hits += n
        elif kind == "late":
            self.executor.stats.prefetch_late += n
        self.overlap.release(layer, layer)

    def _pull_next(self, layer: int, active: torch.Tensor) -> None:
        """Demand-pull the next plane for routed experts that are not fully resident."""
        st = self.executor.stats
        rungs = self.layer_rung(layer)
        for e in active.tolist():
            rung = int(rungs[int(e)].item())
            if rung >= NUM_PLANES:
                st.pull_hits += 1
                continue
            plane = rung
            slot = int(self.pools.pools[plane].slot_for_id[layer, int(e)].item())
            _hit, miss = hit_miss_split(torch.tensor([slot], dtype=torch.int32), 0)
            if int(miss.numel()) == 0:
                st.pull_hits += 1
            else:
                self.executor._fetch(layer, int(e), plane, "host")
                st.pull_misses += 1

    def _prefetch_next(self, layer: int) -> None:
        nxt = layer + 1
        if self.policy is None or nxt >= self.meta.num_layers:
            return
        actions = self._filter(self.policy(self._observation(nxt), self.params))
        demotes = [a for a in actions if not isinstance(a, FetchPlane)]
        fetches = [a for a in actions if isinstance(a, FetchPlane)]
        if demotes:
            self.executor.apply(demotes)
        self.actions_total += len(actions)
        if not fetches:
            return

        def copy() -> None:
            self.executor.apply(fetches)

        self.executor.stats.prefetch_issued += len(fetches)
        self.overlap.prefetch(nxt, nxt, len(fetches), copy)

    # ---- control loop ------------------------------------------------------------------
    def _observation(self, layer: int) -> Observation:
        n_e = self.meta.num_experts
        rung = self.layer_rung(layer).tolist()
        pi = (self.hits_ema[layer] / self.hits_ema[layer].sum().clamp(min=1e-9)).tolist()
        g2 = self.gate2_ema[layer].tolist()
        row_bytes = self.meta.row_bytes
        cap = (self.cfg.p1_slots + self.cfg.p2_slots) * row_bytes
        used = sum(int((p.id_of_slot >= 0).sum()) for p in self.pools.pools[1:]) * row_bytes
        bw = harmonic_mean_bw(self.bw_samples[-16:]) or self.cfg.pcie_bw_bytes_s
        return Observation(
            step=self.step, layer_id=layer, predicted_expert_probs=pi, predicted_gate_sq=g2,
            expert_epsilons=self.epsilon[layer].tolist(), kv_page_importance=[], kv_tier_epsilons={},
            expert_bytes_per_plane=row_bytes, kv_bytes_by_tier={}, m_used=used,
            b_soft=int(self.cfg.b_soft_frac * cap), b_hard=cap, stall_budget_s=self.cfg.slack_s,
            pcie_bw_bytes_s=bw, disk_bw_bytes_s=self.cfg.disk_bw_bytes_s,
            q_m=self.q_m, q_s=self.q_s, q_h=0.0, slack_s=self.cfg.slack_s,
            experts=[
                ExpertState(layer_id=layer, expert_id=e, rung=rung[e], on_host=True, on_disk=False,
                            bytes_resident=rung[e] * row_bytes)
                for e in range(n_e)
            ],
            kv_pages=[],
        )

    def _filter(self, actions: list[Action]) -> list[Action]:
        """P0 is pinned: drop plane-0 actions and expert skipping."""
        keep: list[Action] = []
        for a in actions:
            if isinstance(a, SkipExpert) or (isinstance(a, (FetchPlane, DemotePlane)) and a.plane == 0):
                self.skipped_p0_actions += 1
            else:
                keep.append(a)
        return keep

    @torch.no_grad()
    def end_step(self) -> None:
        a = self.cfg.ema_alpha
        total = self.hits_acc.sum(dim=1, keepdim=True).clamp(min=1.0)
        self.hits_ema = a * (self.hits_acc / total) + (1 - a) * self.hits_ema
        seen = self.hits_acc > 0
        mean_g2 = self.gate2_acc / self.hits_acc.clamp(min=1.0)
        self.gate2_ema = torch.where(seen, a * mean_g2 + (1 - a) * self.gate2_ema, self.gate2_ema)
        self.hits_acc.zero_()
        self.gate2_acc.zero_()
        for p in self.pools.pools[1:]:
            p.step += 1
        stall = 0.0
        row_bytes = self.meta.row_bytes
        m_used = sum(int((p.id_of_slot >= 0).sum()) for p in self.pools.pools[1:]) * row_bytes
        b_soft = int(self.cfg.b_soft_frac * (self.cfg.p1_slots + self.cfg.p2_slots) * row_bytes)
        self.q_m, self.q_s = update_queues(self.q_m, self.q_s, m_used, b_soft, stall, self.cfg.tau_slo_s)
        self.step += 1
        if self.step % self.cfg.stats_every_steps == 0:
            self.dump_stats()

    def stats(self) -> dict[str, object]:
        st = self.executor.stats
        return {
            "step": self.step, "policy": self.cfg.policy, "rung_histogram": self.rung_histogram(),
            "actions_total": self.actions_total, "skipped_p0_actions": self.skipped_p0_actions,
            "fetches": st.fetches, "demotes": st.demotes, "bytes_pcie": st.bytes_pcie,
            "slot_evictions": sum(p.evictions for p in self.pools.pools),
            "pull_hits": st.pull_hits, "pull_misses": st.pull_misses,
            "prefetch_issued": st.prefetch_issued, "prefetch_hits": st.prefetch_hits,
            "prefetch_late": st.prefetch_late,
            "apply_seconds": self.apply_seconds, "q_m": self.q_m, "q_s": self.q_s,
        }

    def dump_stats(self) -> None:
        Path(self.cfg.stats_path).write_text(json.dumps(self.stats(), indent=2))


def make_pool_view(pool: PlaneSlotPool) -> int:
    """Number of occupied slots (used by tests and stats)."""
    return int((pool.id_of_slot >= 0).sum())
