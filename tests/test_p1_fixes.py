"""P1 regression tests: each failed before the corresponding fix."""

from __future__ import annotations

import torch

from abrmoe.kv.manager import MixedKVManager
from abrmoe.model.config import tiny_test_config
from abrmoe.model.model import Qwen3MoeLM, make_default_kv
from abrmoe.policy.controller import decide
from abrmoe.policy.types import ControllerParams, ExpertState, FetchPlane, Observation
from abrmoe.quant.hadamard import apply_incoherence_activation
from abrmoe.quant.planes import build_residual_planes, dequant_prefix
from abrmoe.store.plane_pools import MultiPlanePools

CPU = torch.device("cpu")


def _model() -> Qwen3MoeLM:
    cfg = tiny_test_config()
    m = Qwen3MoeLM(cfg, None, CPU, torch.float32)
    m.init_weights(0)
    m.eval()
    return m


def test_mixed_kv_full_forward_matches_contiguous() -> None:
    m = _model()
    cfg = tiny_test_config()
    ids = torch.randint(0, cfg.vocab_size, (1, 12))
    nxt = torch.randint(0, cfg.vocab_size, (1, 1))
    ref_kv = make_default_kv(cfg, 1, 64, CPU, torch.float32)
    mix_kv = MixedKVManager(
        config=cfg, max_batch=1, max_seq=64, page_tokens=4, sink_tokens=2,
        recent_window=4, gamma=0.9, device=CPU, dtype=torch.float32,
    )
    with torch.no_grad():
        assert torch.allclose(m.forward(ids, ref_kv, None), m.forward(ids, mix_kv, None), atol=1e-5)
        assert torch.allclose(m.forward(nxt, ref_kv, None), m.forward(nxt, mix_kv, None), atol=1e-5)
    assert mix_kv.seq_length() == 13


def test_rotated_activation_matches_original_matmul() -> None:
    torch.manual_seed(0)
    w = torch.randn(64, 128) * 0.05
    x = torch.randn(256, 128)
    b = build_residual_planes(w, None, 32, 0, 10, 0, 64)
    y = x @ w.T
    xr = apply_incoherence_activation(x, b.signs, 64)
    errs = [
        ((xr @ dequant_prefix(b, r).T - y).norm() / y.norm()).item() for r in (1, 2, 3)
    ]
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] < 0.08
    # sanity: unrotated use is broken
    assert ((x @ dequant_prefix(b, 3).T - y).norm() / y.norm()).item() > 0.5


def test_rung_follows_pool_residency_after_eviction() -> None:
    pools = MultiPlanePools.create(1, 8, [8, 4, 4], 16, CPU)
    for e in range(4):
        pools.pools[0].ensure(0, torch.tensor([e], dtype=torch.int32))
        pools.pools[1].ensure(0, torch.tensor([e], dtype=torch.int32))
    assert int(pools.rung[0, 0]) == 2
    pools.pools[1].ensure(0, torch.tensor([5], dtype=torch.int32))  # evicts expert 0 plane 1
    assert int(pools.rung[0, 0]) == 1


def test_plane_pool_smaller_than_num_experts_allowed() -> None:
    pools = MultiPlanePools.create(1, 8, [8, 4, 4], 16, CPU)
    pools.pools[1].rebuild(4)
    assert pools.pools[1].cache_size == 4


def _obs(rung: int) -> Observation:
    probs = [1.0]
    return Observation(
        step=0, layer_id=0, predicted_expert_probs=probs, predicted_gate_sq=[1.0],
        expert_epsilons=[[1.0, 0.5, 0.1, 0.01]], kv_page_importance=[], kv_tier_epsilons={},
        expert_bytes_per_plane=1000, kv_bytes_by_tier={}, m_used=0, b_soft=10**9, b_hard=10**9,
        stall_budget_s=1.0, pcie_bw_bytes_s=1e9, disk_bw_bytes_s=1e9, q_m=0.0, q_s=0.0, q_h=0.0,
        slack_s=1.0,
        experts=[ExpertState(layer_id=0, expert_id=0, rung=rung, on_host=True, on_disk=False,
                             bytes_resident=1000 * rung)],
        kv_pages=[],
    )


def test_controller_only_offers_next_plane() -> None:
    params = ControllerParams(v=1.0, hysteresis=1.0, tau_slo=1.0, gamma_importance=0.9,
                              sink_tokens=4, recent_window_tokens=128, page_tokens=16, max_rung=3)
    fetches = [a for a in decide(_obs(1), params) if isinstance(a, FetchPlane)]
    assert [a.plane for a in fetches] == [1]
