"""P6: serving runtime on a tiny real bank (CPU): plane parity, residency<->rung, policy effects."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from abrmoe.model.config import tiny_test_config
from abrmoe.model.layers import RotaryEmbedding
from abrmoe.model.loader import CheckpointReader, load_decoder_layer, load_embed
from abrmoe.quant.calibrate import attention_block, rope_and_mask, route
from abrmoe.quant.pipeline import moe_forward_bf16, quantize_model
from abrmoe_vllm.runtime import AbrConfig, AbrRuntime
from tests.test_p4_pipeline import _write_hf_checkpoint

CPU = torch.device("cpu")
CFG = tiny_test_config()
L, E = CFG.num_hidden_layers, CFG.num_experts


@pytest.fixture(scope="module")
def bank_and_ckpt(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    tmp = tmp_path_factory.mktemp("p6")
    _hf, ckpt = _write_hf_checkpoint(tmp)
    g = torch.Generator().manual_seed(0)
    calib = torch.randint(0, CFG.vocab_size, (64, 64), generator=g)
    bank = tmp / "bank"
    quantize_model(ckpt, bank, calib, group_size=32, input_block=32, seed=0, min_tokens=16,
                   expert_chunk=4, seq_chunk=16, device=CPU, dtype=torch.float32)
    return bank, ckpt


def _cfg(bank: Path, tmp: Path, policy: str, p1: int, p2: int, static_rung: int) -> AbrConfig:
    return AbrConfig(
        bank_dir=str(bank), policy=policy, static_rung=static_rung, p1_slots=p1, p2_slots=p2,
        layers_per_step=L, ema_alpha=0.5, v=1e6, hysteresis=1.0, tau_slo_s=1.0, slack_s=1e-3,
        pcie_bw_bytes_s=1e9, disk_bw_bytes_s=1e8, b_soft_frac=1.0, dequant_chunk=3,
        stats_path=str(tmp / "stats.json"), stats_every_steps=1000,
    )


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm()).item()


def test_rung_parity_with_bf16_experts(bank_and_ckpt: tuple[Path, Path], tmp_path: Path) -> None:
    bank, ckpt = bank_and_ckpt
    layer = load_decoder_layer(CheckpointReader.open(ckpt), CFG, 0, CPU, torch.float32)
    # in-distribution activations: same random-token source as calibration, through attention
    reader = CheckpointReader.open(ckpt)
    ids = torch.randint(0, CFG.vocab_size, (4, 64), generator=torch.Generator().manual_seed(9))
    h = load_embed(reader, CFG, CPU, torch.float32)(ids)
    cos_sin, causal = rope_and_mask(CFG, RotaryEmbedding(CFG), h)
    z = layer.post_attention_layernorm(attention_block(layer, h, cos_sin, causal)).reshape(-1, CFG.hidden_size)
    w, idx = route(layer, z)
    ref = moe_forward_bf16(layer, z, w, idx)
    errs: list[float] = []
    for rung in (1, 2, 3):
        rt = AbrRuntime(_cfg(bank, tmp_path, "static", L * E, L * E, rung), CPU, torch.float32)
        assert rt.rung_histogram()[rung] == L * E
        errs.append(_rel(rt.apply_layer(0, z, idx, w), ref))
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] < 0.2


def test_rung_follows_residency_under_eviction(bank_and_ckpt: tuple[Path, Path], tmp_path: Path) -> None:
    bank, _ = bank_and_ckpt
    rt = AbrRuntime(_cfg(bank, tmp_path, "static", 3, 2, 1), CPU, torch.float32)
    from abrmoe.policy.types import FetchPlane

    for e in range(5):  # 5 fetches into a 3-slot pool: the oldest two get evicted
        rt.executor.apply([FetchPlane(layer_id=0, expert_id=e, plane=1, source="host")])
    rung = rt.layer_rung(0)
    assert int((rung >= 2).sum()) == 3
    assert torch.equal(rung, rt.pools.rung[0])
    assert sum(rt.rung_histogram().values()) == L * E


def _drive(rt: AbrRuntime, steps: int, hot: tuple[int, int]) -> None:
    g = torch.Generator().manual_seed(1)
    for _ in range(steps):
        for li in range(L):
            z = torch.randn(16, CFG.hidden_size, generator=g)
            idx = torch.tensor([list(hot)] * 16)
            w = torch.full((16, 2), 0.5)
            rt.apply_layer(li, z, idx, w)
        rt.end_step()


def test_abr_upgrades_hot_experts_within_capacity(bank_and_ckpt: tuple[Path, Path], tmp_path: Path) -> None:
    bank, _ = bank_and_ckpt
    rt = AbrRuntime(_cfg(bank, tmp_path, "abr", 4, 2, 1), CPU, torch.float32)
    _drive(rt, 30, (0, 1))
    for li in range(L):
        rung = rt.layer_rung(li)
        assert int(rung[0]) >= 2 and int(rung[1]) >= 2, f"hot experts not upgraded in layer {li}"
    hist = rt.rung_histogram()
    assert hist[2] + hist[3] > 0 and rt.executor.stats.fetches > 0
    assert int((rt.pools.pools[1].id_of_slot >= 0).sum()) <= 4
    assert int((rt.pools.pools[2].id_of_slot >= 0).sum()) <= 2
    assert torch.equal(rt.pools.rung, torch.stack([rt.layer_rung(i) for i in range(L)]))


def test_static_and_lru_policies(bank_and_ckpt: tuple[Path, Path], tmp_path: Path) -> None:
    bank, _ = bank_and_ckpt
    rt = AbrRuntime(_cfg(bank, tmp_path, "static", L * E, 1, 2), CPU, torch.float32)
    assert rt.rung_histogram()[2] == L * E
    before = rt.executor.stats.fetches
    _drive(rt, 3, (0, 1))
    assert rt.executor.stats.fetches == before  # static: no actions
    lru = AbrRuntime(_cfg(bank, tmp_path, "lru_fixed", 4, 1, 1), CPU, torch.float32)
    _drive(lru, 10, (2, 3))
    assert lru.executor.stats.fetches > 0
    assert lru.skipped_p0_actions >= 0
    lru.dump_stats()
    assert (tmp_path / "stats.json").exists()


def test_derived_checkpoint_has_no_expert_tensors(bank_and_ckpt: tuple[Path, Path], tmp_path: Path) -> None:
    import json

    from abrmoe_vllm.make_checkpoint import build

    bank, ckpt = bank_and_ckpt
    cfg = _cfg(bank, tmp_path, "abr", 4, 2, 1)
    dst = tmp_path / "derived"
    build(ckpt, dst, cfg)
    names = set(CheckpointReader.open(dst).weight_map)
    assert names and not any(".mlp.experts." in n for n in names)
    assert "model.embed_tokens.weight" in names and "model.layers.0.mlp.gate.weight" in names
    q = json.loads((dst / "config.json").read_text())["quantization_config"]
    assert q["quant_method"] == "abrmoe" and AbrConfig.model_validate({k: v for k, v in q.items() if k != "quant_method"}) == cfg


def test_routing_resolution_conventions() -> None:
    from abrmoe_vllm.routing import layer_index, resolve_routing, route_from_logits

    assert layer_index("model.layers.17.mlp.experts") == 17
    logits = torch.randn(5, 8)
    w, ids = route_from_logits(logits, 2, True)
    assert torch.allclose(w.sum(-1), torch.ones(5)) and ids.shape == (5, 2)
    w1, i1 = resolve_routing(8, 2, True, (logits,), {})
    w2, i2 = resolve_routing(8, 2, True, (), {"router_logits": logits})
    w3, i3 = resolve_routing(8, 2, True, (w, ids), {})
    w4, i4 = resolve_routing(8, 2, True, (), {"topk_weights": w, "topk_ids": ids})
    for ww, ii in ((w1, i1), (w2, i2), (w3, i3), (w4, i4)):
        assert torch.equal(ii, ids) and torch.allclose(ww, w)


def test_pull_counters_under_a_small_pool(bank_and_ckpt: tuple[Path, Path], tmp_path: Path) -> None:
    bank, _ = bank_and_ckpt
    rt = AbrRuntime(_cfg(bank, tmp_path, "abr", 2, 1, 1), CPU, torch.float32)
    g = torch.Generator().manual_seed(1)
    z = torch.randn(8, CFG.hidden_size, generator=g)
    idx = torch.tensor([[0, 1, 2, 3]] * 8)
    w = torch.full((8, 4), 0.25)
    rt.apply_layer(0, z, idx, w)
    st = rt.executor.stats
    assert st.pull_misses > 0
    assert st.pull_hits + st.pull_misses == 4
    assert st.demotes + sum(p.evictions for p in rt.pools.pools) > 0


def test_pressure_tight_evicts_and_slack_does_not(bank_and_ckpt: tuple[Path, Path], tmp_path: Path) -> None:
    from abrmoe.quant.bank import BankMeta
    from abrmoe_vllm.slots import plan_slots

    bank, _ = bank_and_ckpt
    probe = AbrRuntime(_cfg(bank, tmp_path, "static", 1, 1, 1), CPU, torch.float32)
    meta = BankMeta(
        num_layers=L, num_experts=E, hidden=probe.meta.hidden, inter=probe.meta.inter,
        group_size=probe.meta.group_size, input_block=probe.meta.input_block, seed=probe.meta.seed,
        row_bytes=probe.meta.row_bytes,
    )
    p0 = L * E * meta.row_bytes / (1024**3)
    tight = plan_slots(meta, p0 + 3 * meta.row_bytes / (1024**3), 0.0, 0.0, 0.5)
    assert tight.p1_slots < 4
    rt = AbrRuntime(_cfg(bank, tmp_path, "abr", max(tight.p1_slots, 1), max(tight.p2_slots, 1), 1), CPU, torch.float32)
    _drive(rt, 6, (0, 1))
    _drive(rt, 6, (2, 3))
    assert sum(p.evictions for p in rt.pools.pools) > 0
    assert rt.rung_histogram().get(3, 0) != L * E

    slack = AbrRuntime(_cfg(bank, tmp_path, "abr", L * E, L * E, 1), CPU, torch.float32)
    _drive(slack, 4, (0, 1))
    misses = slack.executor.stats.pull_misses
    evicted = sum(p.evictions for p in slack.pools.pools)
    _drive(slack, 4, (0, 1))
    assert sum(p.evictions for p in slack.pools.pools) == evicted
    assert slack.executor.stats.pull_misses == misses


def test_prefetch_counters_balance(bank_and_ckpt: tuple[Path, Path], tmp_path: Path) -> None:
    bank, _ = bank_and_ckpt
    rt = AbrRuntime(_cfg(bank, tmp_path, "abr", 4, 2, 1), CPU, torch.float32)
    _drive(rt, 3, (0, 1))
    st = rt.executor.stats
    assert st.prefetch_issued > 0
    assert st.prefetch_hits + st.prefetch_late == st.prefetch_issued


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
def test_prefetch_hits_during_gemm() -> None:
    from abrmoe.store.overlap import OverlapBuffer

    device = torch.device("cuda")
    buf = OverlapBuffer(device)
    src = torch.randn(4096, 4096, device="cpu")
    dst = torch.empty(4096, 4096, device=device)

    def copy() -> None:
        dst.copy_(src, non_blocking=True)

    buf.prefetch(1, 1, 1, copy)
    a = torch.randn(4096, 4096, device=device)
    b = torch.randn(4096, 4096, device=device)
    for _ in range(4):
        a = a @ b
    assert buf.wait(1, 1) == "hit"


def test_slot_plan_scales_with_budget() -> None:
    from abrmoe.quant.bank import BankMeta
    from abrmoe_vllm.slots import plan_slots

    meta = BankMeta(num_layers=48, num_experts=128, hidden=2048, inter=768, group_size=128,
                    input_block=256, seed=0, row_bytes=1_300_000)
    small = plan_slots(meta, 16.0, 3.5, 2.0, 0.6)
    big = plan_slots(meta, 24.0, 3.5, 2.0, 0.6)
    assert big.p1_slots + big.p2_slots > small.p1_slots + small.p2_slots > 2
    with pytest.raises(ValueError):
        plan_slots(meta, 8.0, 3.5, 2.0, 0.6)
