"""Trace-driven simulator for ABR controller (runs on Mac/CPU)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from abrmoe.policy.baselines import decide_hobbit, decide_lru_fixed4
from abrmoe.policy.controller import decide, update_queues
from abrmoe.policy.types import (
    ControllerParams,
    ExpertState,
    KvPageState,
    KvTier,
    Observation,
)


class SimConfig(BaseModel):
    num_layers: int
    num_experts: int
    steps: int
    expert_bytes_per_plane: int
    b_soft: int
    b_hard: int
    pcie_bw: float
    disk_bw: float
    v: float
    hysteresis: float
    policy: str

    model_config = {"frozen": True}


class SimResult(BaseModel):
    stall_s: float
    quality_proxy: float
    bytes_moved: int
    final_q_m: float
    actions: int


def _fake_obs(
    step: int,
    layer_id: int,
    cfg: SimConfig,
    q_m: float,
    q_s: float,
    m_used: int,
    probs: list[float],
) -> Observation:
    experts = [
        ExpertState(
            layer_id=layer_id,
            expert_id=e,
            rung=1 if probs[e] > 0.02 else 0,
            on_host=True,
            on_disk=False,
            bytes_resident=cfg.expert_bytes_per_plane if probs[e] > 0.02 else 0,
        )
        for e in range(cfg.num_experts)
    ]
    pages = [
        KvPageState(
            seq_id=0,
            layer_id=layer_id,
            page_id=p,
            tier=KvTier.BF16,
            importance=1.0 / (p + 1),
            pinned=p == 0,
            bytes=4096,
        )
        for p in range(4)
    ]
    eps = [[1.0, 0.4, 0.15, 0.05] for _ in range(cfg.num_experts)]
    return Observation(
        step=step,
        layer_id=layer_id,
        predicted_expert_probs=probs,
        predicted_gate_sq=[p * p for p in probs],
        expert_epsilons=eps,
        kv_page_importance=[pg.importance for pg in pages],
        kv_tier_epsilons={
            "bf16": 0.0,
            "fp8": 0.02,
            "int4": 0.08,
            "int2": 0.2,
            "evicted": 1.0,
        },
        expert_bytes_per_plane=cfg.expert_bytes_per_plane,
        kv_bytes_by_tier={"bf16": 4096, "fp8": 2048, "int4": 1024, "int2": 512, "evicted": 0},
        m_used=m_used,
        b_soft=cfg.b_soft,
        b_hard=cfg.b_hard,
        stall_budget_s=0.001,
        pcie_bw_bytes_s=cfg.pcie_bw,
        disk_bw_bytes_s=cfg.disk_bw,
        q_m=q_m,
        q_s=q_s,
        q_h=0.0,
        slack_s=0.0005,
        experts=experts,
        kv_pages=pages,
    )


def run_sim(cfg: SimConfig, seed: int) -> SimResult:
    import random

    rng = random.Random(seed)
    params = ControllerParams(
        v=cfg.v,
        hysteresis=cfg.hysteresis,
        tau_slo=0.0002,
        gamma_importance=0.9,
        sink_tokens=4,
        recent_window_tokens=128,
        page_tokens=16,
        max_rung=3,
    )
    policy_fn = {
        "abr": decide,
        "lru": decide_lru_fixed4,
        "hobbit": decide_hobbit,
    }[cfg.policy]

    q_m = 0.0
    q_s = 0.0
    m_used = cfg.b_soft // 2
    stall = 0.0
    quality = 0.0
    bytes_moved = 0
    n_actions = 0

    for step in range(cfg.steps):
        layer = step % cfg.num_layers
        # sparse routing probs
        probs = [0.0] * cfg.num_experts
        for _ in range(8):
            probs[rng.randrange(cfg.num_experts)] += 1.0
        s = sum(probs) or 1.0
        probs = [p / s for p in probs]
        obs = _fake_obs(step, layer, cfg, q_m, q_s, m_used, probs)
        actions = policy_fn(obs, params)
        n_actions += len(actions)
        step_bytes = 0
        for a in actions:
            kind = a.kind
            if kind in ("fetch_plane", "refine", "promote"):
                step_bytes += cfg.expert_bytes_per_plane
                m_used += cfg.expert_bytes_per_plane
            elif kind in ("demote_plane", "skip"):
                m_used = max(0, m_used - cfg.expert_bytes_per_plane)
            elif kind == "evict_kv":
                m_used = max(0, m_used - 4096)
            elif kind == "retier_kv":
                m_used = max(0, m_used - 1024)
        bytes_moved += step_bytes
        step_stall = step_bytes / cfg.pcie_bw if cfg.pcie_bw > 0 else 0.0
        stall += step_stall
        # quality proxy: expected distortion of top probs at rung assumption
        for e, p in enumerate(probs):
            quality += p * 0.15  # assume mid rung residual
        q_m, q_s = update_queues(q_m, q_s, m_used, cfg.b_soft, step_stall, params.tau_slo)
        if m_used > cfg.b_hard:
            m_used = cfg.b_hard

    return SimResult(
        stall_s=stall,
        quality_proxy=quality,
        bytes_moved=bytes_moved,
        final_q_m=q_m,
        actions=n_actions,
    )
