"""Baseline policies sharing decide(obs, params) -> list[Action] signature."""

from __future__ import annotations

from abrmoe.policy.types import (
    Action,
    ControllerParams,
    DemotePlane,
    ExpertState,
    FetchPlane,
    Observation,
)


def _layer_experts(obs: Observation) -> list[ExpertState]:
    return [e for e in obs.experts if e.layer_id == obs.layer_id]


def decide_lru_fixed4(obs: Observation, params: ControllerParams) -> list[Action]:
    """FreeToken-style: keep top predicted experts at rung 2 (4-bit); demote cold."""
    del params
    experts = _layer_experts(obs)
    ranked = sorted(
        experts,
        key=lambda e: obs.predicted_expert_probs[e.expert_id],
        reverse=True,
    )
    keep = max(1, obs.b_soft // max(1, obs.expert_bytes_per_plane * 2))
    actions: list[Action] = []
    for i, e in enumerate(ranked):
        target = 2 if i < keep else 0
        if e.rung < target:
            for plane in range(e.rung, target):
                actions.append(
                    FetchPlane(
                        layer_id=e.layer_id,
                        expert_id=e.expert_id,
                        plane=plane,
                        source="host" if e.on_host else "disk",
                    )
                )
        elif e.rung > target:
            for plane in range(e.rung - 1, target - 1, -1):
                actions.append(
                    DemotePlane(layer_id=e.layer_id, expert_id=e.expert_id, plane=plane)
                )
    return actions


def decide_lfu(obs: Observation, params: ControllerParams) -> list[Action]:
    """LFU proxy: use EWMA probs already in observation (same as LRU ranking)."""
    return decide_lru_fixed4(obs, params)


def decide_hobbit(obs: Observation, params: ControllerParams) -> list[Action]:
    """HOBBIT-like: miss -> fetch P0 only if gate weight low; else full rung 2."""
    del params
    actions: list[Action] = []
    for e in _layer_experts(obs):
        pi = obs.predicted_expert_probs[e.expert_id]
        if pi < 1e-8:
            continue
        target = 1 if pi < 0.05 else 2
        if e.rung < target:
            for plane in range(e.rung, target):
                actions.append(
                    FetchPlane(
                        layer_id=e.layer_id,
                        expert_id=e.expert_id,
                        plane=plane,
                        source="host" if e.on_host else "disk",
                    )
                )
    return actions


def decide_static_mixed(obs: Observation, params: ControllerParams) -> list[Action]:
    """EdgeMoE-like: hottest 25% at rung 3, next 25% at 2, rest at 1 if budget allows."""
    del params
    experts = _layer_experts(obs)
    ranked = sorted(
        experts,
        key=lambda e: obs.predicted_expert_probs[e.expert_id],
        reverse=True,
    )
    n = len(ranked)
    actions: list[Action] = []
    for i, e in enumerate(ranked):
        if i < n // 4:
            target = 3
        elif i < n // 2:
            target = 2
        else:
            target = 1
        if e.rung < target:
            for plane in range(e.rung, target):
                actions.append(
                    FetchPlane(
                        layer_id=e.layer_id,
                        expert_id=e.expert_id,
                        plane=plane,
                        source="host" if e.on_host else "disk",
                    )
                )
    return actions
