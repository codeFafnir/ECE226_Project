"""BF16 expert weights in CPU RAM. A GPU slot cache holds the experts ABR keeps hot.

Pinned experts are the ones the hit EMA keeps using. Prefetch copies only into
empty slots. A demand miss may evict an unpinned resident, and evicts a pin
only when the experts used in this forward do not fit otherwise.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from abrmoe.store.moe_apply import experts
from abrmoe.store.overlap import OverlapBuffer
from abrmoe.stream.executor import StreamStats

_REMAP_POSITIONS = 18432 * 8


def reserve_for(slots: int) -> int:
    if slots > 8:
        return 8
    if slots < 2:
        return 0
    return slots // 2


def choose_slot_count(unique_max: int) -> int:
    if unique_max > 32:
        return 64
    return 32


def _profiling() -> bool:
    try:
        from vllm.forward_context import get_forward_context
    except ImportError:
        return False
    ctx = get_forward_context()
    return getattr(ctx, "attn_metadata", None) is None


def _pin(weight: torch.Tensor) -> torch.Tensor:
    cpu = weight.detach()
    if cpu.device.type == "cpu" and cpu.is_contiguous():
        return cpu
    return cpu.to("cpu").contiguous()


class ExpertCache:
    def __init__(
        self,
        gate: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        slots: int,
        device: torch.device,
        stats_path: str,
    ) -> None:
        if gate.shape != up.shape:
            raise ValueError("gate and up shapes differ")
        self.slots = slots
        self.reserve = reserve_for(slots)
        self.device = device
        self.n_layers, self.n_experts, self.inter, self.hidden = gate.shape
        self.cpu_gate = _pin(gate)
        self.cpu_up = _pin(up)
        self.cpu_w2 = _pin(down)
        self.slot_for_id = torch.full((self.n_layers, self.n_experts), -1, dtype=torch.int32, device=device)
        self.id_of_slot = torch.full((self.n_layers, slots), -1, dtype=torch.int32, device=device)
        self.usage = torch.zeros((self.n_layers, slots), dtype=torch.int64, device=device)
        self.pinned = torch.zeros((self.n_layers, self.n_experts), dtype=torch.int32, device=device)
        rows = slots + 1
        self.gpu_w13 = torch.zeros((self.n_layers, rows, self.inter * 2, self.hidden), device=device, dtype=gate.dtype)
        self.gpu_w2 = torch.zeros((self.n_layers, rows, self.hidden, self.inter), device=device, dtype=down.dtype)
        self.stage13 = torch.empty((slots, self.inter * 2, self.hidden), dtype=gate.dtype)
        self.stage2 = torch.empty((slots, self.hidden, self.inter), dtype=down.dtype)
        self.tick = 0
        self.forwards = 0
        self.stats = StreamStats()
        self.stats_path = stats_path
        self.overlap = OverlapBuffer(device)
        self.hits_ema = torch.full((self.n_layers, self.n_experts), 1.0 / self.n_experts, device=device)
        self.hits_acc = torch.zeros((self.n_layers, self.n_experts), device=device)
        self.expert_bytes = int(self.cpu_gate[0, 0].numel() + self.cpu_up[0, 0].numel() + self.cpu_w2[0, 0].numel()) * self.cpu_gate.element_size()
        self.unique_max = [0 for _ in range(self.n_layers)]
        self.pending: list[list[int]] = [[] for _ in range(self.n_layers)]
        self.dirty = torch.zeros((self.n_layers, slots), dtype=torch.int32, device=device) if device.type == "cuda" else None
        self.fresh = torch.zeros((slots,), dtype=torch.int32, device=device) if device.type == "cuda" else None
        self.step = torch.zeros((), dtype=torch.int64, device=device) if device.type == "cuda" else None
        self.pin_evict_buf = torch.zeros((), dtype=torch.int32, device=device) if device.type == "cuda" else None
        self.remap = torch.empty((_REMAP_POSITIONS,), dtype=torch.int32, device=device) if device.type == "cuda" else None

    def resident(self, layer: int) -> int:
        return int((self.slot_for_id[layer] >= 0).sum())

    def _capturing(self) -> bool:
        return self.device.type == "cuda" and torch.cuda.is_current_stream_capturing()

    def _copy_pairs(self, layer: int, expert_ids: list[int], slot_ids: list[int]) -> None:
        if not expert_ids:
            return
        slots_idx = torch.tensor(slot_ids, dtype=torch.long, device=self.device)
        stage13 = self.stage13[: len(expert_ids)]
        stage2 = self.stage2[: len(expert_ids)]
        for row, expert in enumerate(expert_ids):
            stage13[row, : self.inter].copy_(self.cpu_gate[layer, expert])
            stage13[row, self.inter :].copy_(self.cpu_up[layer, expert])
            stage2[row].copy_(self.cpu_w2[layer, expert])
        self.gpu_w13[layer].index_copy_(0, slots_idx, stage13.to(self.device))
        self.gpu_w2[layer].index_copy_(0, slots_idx, stage2.to(self.device))
        self.stats.fetches += len(expert_ids)
        self.stats.bytes_pcie += self.expert_bytes * len(expert_ids)

    def _occupied(self, layer: int, slot: int) -> int:
        return int(self.id_of_slot[layer, slot])

    def _take(self, layer: int, expert: int, slot: int) -> None:
        old = self._occupied(layer, slot)
        if old >= 0:
            self.slot_for_id[layer, old] = -1
            self.stats.slot_evictions += 1
            if int(self.pinned[layer, old]) == 1:
                self.stats.pin_evictions += 1
        self.id_of_slot[layer, slot] = expert
        self.slot_for_id[layer, expert] = slot
        self.usage[layer, slot] = self.tick

    def _victim(self, layer: int, protect: set[int], pins: bool) -> int | None:
        best: int | None = None
        best_u: int | None = None
        for slot in range(self.slots):
            expert = self._occupied(layer, slot)
            if expert < 0:
                return slot
            if expert in protect:
                continue
            if not pins and int(self.pinned[layer, expert]) == 1:
                continue
            used = int(self.usage[layer, slot])
            if best is None or best_u is None or used < best_u:
                best = slot
                best_u = used
        return best

    def _place(self, layer: int, wave: list[int]) -> list[int]:
        self.tick += 1
        protect = set(wave)
        missing: list[int] = []
        for expert in wave:
            slot = int(self.slot_for_id[layer, expert])
            if slot >= 0:
                self.usage[layer, slot] = self.tick
                continue
            missing.append(expert)
        placed: list[int] = []
        for expert in missing:
            slot = self._victim(layer, protect, False)
            if slot is None:
                slot = self._victim(layer, protect, True)
            if slot is None:
                break
            self._take(layer, expert, slot)
            placed.append(expert)
        return placed

    def _mask(self, ids: torch.Tensor, wave: list[int]) -> torch.Tensor:
        mask = torch.zeros(ids.shape, dtype=torch.bool, device=ids.device)
        for expert in wave:
            mask |= ids == expert
        return mask

    def _grouped(self, layer: int, x: torch.Tensor, ids: torch.Tensor, weight: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not bool(mask.any()):
            return torch.zeros(x.shape[0], x.shape[-1], dtype=x.dtype, device=x.device)
        rows = self.slot_for_id[layer].index_select(0, ids.reshape(-1).to(dtype=torch.long)).view_as(ids)
        safe = torch.where(mask, rows, torch.full_like(rows, self.slots))
        scaled = torch.where(mask, weight, torch.zeros_like(weight))
        return experts(x, self.gpu_w13[layer], self.gpu_w2[layer], safe, scaled)

    def _waves(self, layer: int, active: list[int]) -> list[list[int]]:
        resident = [expert for expert in active if int(self.slot_for_id[layer, expert]) >= 0]
        absent = [expert for expert in active if int(self.slot_for_id[layer, expert]) < 0]
        ordered = resident + absent
        return [ordered[start : start + self.slots] for start in range(0, len(ordered), self.slots)]

    def _consume(self, layer: int, active: set[int]) -> None:
        kind = self.overlap.wait(layer, layer)
        issued = self.overlap.counts[layer % 2]
        if kind == "late":
            self.stats.prefetch_late += issued
        used = sum(1 for expert in self.pending[layer] if expert in active)
        self.stats.prefetch_hits += used
        self.pending[layer] = []
        self.overlap.release(layer, layer)

    def _prefetch(self, layer: int) -> None:
        nxt = layer + 1
        if nxt >= self.n_layers or self._capturing():
            return
        empty = (self.id_of_slot[nxt] < 0).nonzero().flatten()
        n_empty = int(empty.numel())
        if n_empty == 0:
            return
        scores = self.hits_ema[nxt].clone()
        scores[self.slot_for_id[nxt] >= 0] = -1
        available = int((scores >= 0).sum())
        if available == 0:
            return
        chosen = torch.topk(scores, min(n_empty, available)).indices.tolist()
        chosen = [int(expert) for expert in chosen if float(scores[int(expert)]) >= 0]
        if not chosen:
            return
        slots = [int(slot) for slot in empty[: len(chosen)].tolist()]
        self.tick += 1
        for expert, slot in zip(chosen, slots):
            self.id_of_slot[nxt, slot] = expert
            self.slot_for_id[nxt, expert] = slot
            self.usage[nxt, slot] = self.tick

        def copy() -> None:
            self._copy_pairs(nxt, chosen, slots)

        self.stats.prefetch_issued += len(chosen)
        self.pending[nxt] = chosen
        self.overlap.prefetch(nxt, nxt, len(chosen), copy)

    def _pull_counts(self, layer: int, active: list[int]) -> None:
        if not active:
            return
        index = torch.tensor(active, dtype=torch.long, device=self.device)
        slots = self.slot_for_id[layer].index_select(0, index)
        self.stats.pull_hits += int((slots >= 0).sum())
        self.stats.pull_misses += int((slots < 0).sum())

    def _apply_eager(self, layer: int, x: torch.Tensor, ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        flat = ids.detach().reshape(-1)
        flat = flat[flat >= 0]
        self.hits_acc[layer] += torch.bincount(flat.long().cpu(), minlength=self.n_experts).to(self.hits_acc.device).float()
        active = [int(expert) for expert in torch.unique(flat.detach().cpu()).tolist()]
        if not _profiling():
            self.unique_max[layer] = max(self.unique_max[layer], len(active))
        self._consume(layer, set(active))
        self._pull_counts(layer, active)
        out = torch.zeros(x.shape[0], x.shape[-1], dtype=x.dtype, device=x.device)
        for wave in self._waves(layer, active):
            resident = [expert for expert in wave if int(self.slot_for_id[layer, expert]) >= 0]
            placed = self._place(layer, wave)
            overflow = [expert for expert in wave if expert not in resident and expert not in placed]
            if self.device.type == "cuda" and placed and resident:
                copied = self._copy_side(layer, placed)
                out = out + self._grouped(layer, x, ids, weight, self._mask(ids, resident))
                copied.synchronize()
                out = out + self._grouped(layer, x, ids, weight, self._mask(ids, placed))
            else:
                self._copy_pairs(layer, placed, [int(self.slot_for_id[layer, expert]) for expert in placed])
                ready = resident + placed
                if ready:
                    out = out + self._grouped(layer, x, ids, weight, self._mask(ids, ready))
            for expert in overflow:
                out = out + self._scratch(layer, x, ids, weight, expert)
        self._prefetch(layer)
        return out

    def _scratch(self, layer: int, x: torch.Tensor, ids: torch.Tensor, weight: torch.Tensor, expert: int) -> torch.Tensor:
        row = self.gpu_w13[layer, self.slots]
        row[: self.inter].copy_(self.cpu_gate[layer, expert].to(self.device))
        row[self.inter :].copy_(self.cpu_up[layer, expert].to(self.device))
        self.gpu_w2[layer, self.slots].copy_(self.cpu_w2[layer, expert].to(self.device))
        self.stats.fetches += 1
        self.stats.bytes_pcie += self.expert_bytes
        mask = ids == expert
        safe = torch.full(ids.shape, self.slots, dtype=ids.dtype, device=ids.device)
        scaled = torch.where(mask, weight, torch.zeros_like(weight))
        return experts(x, self.gpu_w13[layer], self.gpu_w2[layer], safe, scaled)

    def _copy_side(self, layer: int, expert_ids: list[int]) -> torch.cuda.Event:
        slots = [int(self.slot_for_id[layer, expert]) for expert in expert_ids]
        stream = self.overlap.stream
        if stream is None:
            raise RuntimeError("expert cache side copy needs a CUDA stream")
        with torch.cuda.stream(stream):
            self._copy_pairs(layer, expert_ids, slots)
        event = torch.cuda.Event()
        event.record(stream)
        return event

    def _apply_captured(self, layer: int, x: torch.Tensor, ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        from abrmoe.store.expert_gather import place_and_copy

        if self.dirty is None or self.fresh is None or self.step is None or self.pin_evict_buf is None or self.remap is None:
            raise RuntimeError("CUDA graph expert cache is missing its slot buffers")
        topk = int(ids.shape[1])
        width = max(1, self.slots // topk)
        out = torch.zeros(x.shape[0], x.shape[-1], dtype=x.dtype, device=x.device)
        for start in range(0, int(ids.shape[0]), width):
            stop = min(int(ids.shape[0]), start + width)
            piece_ids = ids[start:stop]
            place_and_copy(
                piece_ids,
                self.slot_for_id[layer],
                self.id_of_slot[layer],
                self.usage[layer],
                self.pinned[layer],
                self.dirty[layer],
                self.fresh,
                self.step,
                self.pin_evict_buf,
                self.cpu_gate[layer],
                self.cpu_up[layer],
                self.cpu_w2[layer],
                self.gpu_w13[layer],
                self.gpu_w2[layer],
                self.remap,
            )
            local = self.remap[: piece_ids.shape[0] * topk].view(piece_ids.shape[0], topk)
            out[start:stop] = experts(
                x[start:stop], self.gpu_w13[layer], self.gpu_w2[layer], local, weight[start:stop]
            )
        return out

    def apply(self, layer: int, x: torch.Tensor, ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self._capturing():
            return self._apply_captured(layer, x, ids, weight)
        return self._apply_eager(layer, x, ids, weight)

    def end_step(self) -> None:
        self.forwards += 1
        total = self.hits_acc.sum(dim=1, keepdim=True).clamp(min=1.0)
        self.hits_ema = 0.5 * (self.hits_acc / total) + 0.5 * self.hits_ema
        self.hits_acc.zero_()
        budget = self.slots - self.reserve
        if self.forwards < 2 or budget <= 0:
            return
        chosen = torch.topk(self.hits_ema, budget, dim=1).indices
        self.pinned.zero_()
        self.pinned.scatter_(1, chosen, 1)

    def dump(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "slots": self.slots,
            "demotes": self.stats.demotes,
            "slot_evictions": self.stats.slot_evictions,
            "pin_evictions": self.stats.pin_evictions,
            "pull_hits": self.stats.pull_hits,
            "pull_misses": self.stats.pull_misses,
            "prefetch_issued": self.stats.prefetch_issued,
            "prefetch_hits": self.stats.prefetch_hits,
            "prefetch_late": self.stats.prefetch_late,
            "fetches": self.stats.fetches,
            "bytes_pcie": self.stats.bytes_pcie,
            "unique_max": list(self.unique_max),
        }
        if not self._capturing():
            Path(self.stats_path).write_text(json.dumps(payload, indent=2))
        return payload
