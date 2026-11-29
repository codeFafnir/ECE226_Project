"""Phase 8: controller unit tests."""

from __future__ import annotations

from abrmoe.policy.bandwidth import BwSample, harmonic_mean_bw, stall_seconds
from abrmoe.policy.controller import decide, update_queues
from abrmoe.policy.predictor import blend_lookahead, ewma_update
from abrmoe.policy.types import (
    ControllerParams,
    ExpertState,
    KvPageState,
    KvTier,
    Observation,
)


def _obs(m_used: int, b_soft: int, b_hard: int, q_m: float) -> Observation:
    experts = [
        ExpertState(
            layer_id=0,
            expert_id=i,
            rung=1 if i < 2 else 0,
            on_host=True,
            on_disk=False,
            bytes_resident=1000 if i < 2 else 0,
        )
        for i in range(4)
    ]
    probs = [0.4, 0.3, 0.2, 0.1]
    return Observation(
        step=0,
        layer_id=0,
        predicted_expert_probs=probs,
        predicted_gate_sq=[p * p for p in probs],
        expert_epsilons=[[1.0, 0.5, 0.2, 0.05] for _ in range(4)],
        kv_page_importance=[1.0, 0.1],
        kv_tier_epsilons={"bf16": 0.0, "fp8": 0.02, "int4": 0.1, "int2": 0.3, "evicted": 1.0},
        expert_bytes_per_plane=1000,
        kv_bytes_by_tier={"bf16": 500, "fp8": 250, "int4": 125, "int2": 64, "evicted": 0},
        m_used=m_used,
        b_soft=b_soft,
        b_hard=b_hard,
        stall_budget_s=0.01,
        pcie_bw_bytes_s=1e9,
        disk_bw_bytes_s=1e8,
        q_m=q_m,
        q_s=0.0,
        q_h=0.0,
        slack_s=0.01,
        experts=experts,
        kv_pages=[
            KvPageState(
                seq_id=0,
                layer_id=0,
                page_id=0,
                tier=KvTier.BF16,
                importance=1.0,
                pinned=True,
                bytes=500,
            ),
            KvPageState(
                seq_id=0,
                layer_id=0,
                page_id=1,
                tier=KvTier.BF16,
                importance=0.01,
                pinned=False,
                bytes=500,
            ),
        ],
    )


def test_harmonic_mean() -> None:
    s = [BwSample(bytes_moved=100, seconds=1.0), BwSample(bytes_moved=100, seconds=2.0)]
    # rates 100 and 50 -> H = 2/(1/100+1/50)=66.666
    assert abs(harmonic_mean_bw(s) - 200 / 3) < 1e-6


def test_stall() -> None:
    assert stall_seconds(1000, 1000, 0.5) == 0.5
    assert stall_seconds(100, 1000, 0.5) == 0.0


def test_queues() -> None:
    q_m, q_s = update_queues(0.0, 0.0, 110, 100, 0.01, 0.001)
    assert q_m == 10.0
    assert abs(q_s - 0.009) < 1e-9


def test_decide_hard_cap() -> None:
    params = ControllerParams(
        v=1.0,
        hysteresis=1.2,
        tau_slo=0.001,
        gamma_importance=0.9,
        sink_tokens=4,
        recent_window_tokens=128,
        page_tokens=16,
        max_rung=3,
    )
    obs = _obs(m_used=5000, b_soft=2000, b_hard=2500, q_m=10.0)
    actions = decide(obs, params)
    assert isinstance(actions, list)
    # under pressure should produce demote/retier-ish actions
    kinds = {a.kind for a in actions}
    assert kinds & {"demote_plane", "skip", "retier_kv", "evict_kv", "fetch_plane"}


def test_pinned_kv_not_demoted_candidate_only_unpinned() -> None:
    params = ControllerParams(
        v=0.1,
        hysteresis=1.0,
        tau_slo=0.001,
        gamma_importance=0.9,
        sink_tokens=4,
        recent_window_tokens=128,
        page_tokens=16,
        max_rung=3,
    )
    obs = _obs(1000, 5000, 8000, 0.0)
    actions = decide(obs, params)
    for a in actions:
        if a.kind in ("retier_kv", "evict_kv"):
            assert a.page_id != 0


def test_ewma_blend() -> None:
    a = ewma_update([0.0, 1.0], [1.0, 0.0], 0.5)
    assert a == [0.5, 0.5]
    b = blend_lookahead([1.0, 0.0], [0.0, 1.0], 0.5)
    assert abs(sum(b) - 1.0) < 1e-9
