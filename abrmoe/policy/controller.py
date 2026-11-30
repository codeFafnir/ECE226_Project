"""Unified Lyapunov ABR controller. Pure decide() — no side effects."""

from __future__ import annotations

from abrmoe.policy.bandwidth import stall_seconds
from abrmoe.policy.types import (
    Action,
    ControllerParams,
    DemotePlane,
    EvictKV,
    ExpertState,
    FetchPlane,
    KvPageState,
    KvTier,
    Observation,
    RetierKV,
    SkipExpert,
)

_TIER_ORDER: list[KvTier] = [
    KvTier.BF16,
    KvTier.FP8,
    KvTier.INT4,
    KvTier.INT2,
    KvTier.EVICTED,
]


def _tier_index(tier: KvTier) -> int:
    return _TIER_ORDER.index(tier)


def _expert_distortion(pi: float, g2: float, eps: float) -> float:
    return pi * g2 * eps


def _kv_distortion(importance: float, eps: float) -> float:
    return importance * eps


def update_queues(
    q_m: float,
    q_s: float,
    m_used: int,
    b_soft: int,
    stall: float,
    tau_slo: float,
) -> tuple[float, float]:
    q_m_next = max(0.0, q_m + float(m_used - b_soft))
    q_s_next = max(0.0, q_s + stall - tau_slo)
    return q_m_next, q_s_next


def _candidate_fetch(
    obs: Observation,
    params: ControllerParams,
    e: ExpertState,
) -> list[tuple[float, float, Action]]:
    """Return (value_density, bytes, action) candidates for upgrading e."""
    out: list[tuple[float, float, Action]] = []
    if e.expert_id >= len(obs.predicted_expert_probs):
        return out
    pi = obs.predicted_expert_probs[e.expert_id]
    g2 = obs.predicted_gate_sq[e.expert_id]
    eps_row = obs.expert_epsilons[e.expert_id]
    # planes are nested: only the next plane is a valid fetch
    for plane in range(e.rung, min(e.rung + 1, params.max_rung)):
        new_rung = plane + 1
        old_eps = eps_row[e.rung] if e.rung < len(eps_row) else 1.0
        new_eps = eps_row[new_rung] if new_rung < len(eps_row) else eps_row[-1]
        delta_d = _expert_distortion(pi, g2, old_eps) - _expert_distortion(pi, g2, new_eps)
        nbytes = float(obs.expert_bytes_per_plane)
        source = "host" if e.on_host else "disk"
        bw = obs.pcie_bw_bytes_s if source == "host" else min(obs.pcie_bw_bytes_s, obs.disk_bw_bytes_s)
        stall = stall_seconds(int(nbytes), bw, obs.slack_s)
        value = params.v * delta_d - obs.q_m * nbytes - obs.q_s * stall
        density = value / nbytes if nbytes > 0 else value
        out.append(
            (
                density,
                nbytes,
                FetchPlane(
                    layer_id=e.layer_id,
                    expert_id=e.expert_id,
                    plane=plane,
                    source=source,  # type: ignore[arg-type]
                ),
            )
        )
    return out


def _candidate_demote(
    obs: Observation,
    params: ControllerParams,
    e: ExpertState,
) -> list[tuple[float, float, Action]]:
    out: list[tuple[float, float, Action]] = []
    if e.rung <= 0:
        return out
    pi = obs.predicted_expert_probs[e.expert_id]
    g2 = obs.predicted_gate_sq[e.expert_id]
    eps_row = obs.expert_epsilons[e.expert_id]
    plane = e.rung - 1
    new_rung = e.rung - 1
    old_eps = eps_row[e.rung] if e.rung < len(eps_row) else eps_row[-1]
    new_eps = eps_row[new_rung] if new_rung < len(eps_row) else 1.0
    delta_d = _expert_distortion(pi, g2, new_eps) - _expert_distortion(pi, g2, old_eps)
    nbytes = float(obs.expert_bytes_per_plane)
    # demote value: Q_m * bytes_freed - V * h * delta_D
    value = obs.q_m * nbytes - params.v * params.hysteresis * delta_d
    density = value / nbytes if nbytes > 0 else value
    out.append(
        (
            density,
            -nbytes,
            DemotePlane(layer_id=e.layer_id, expert_id=e.expert_id, plane=plane),
        )
    )
    if e.rung == 1 and pi < 1e-6:
        out.append(
            (
                obs.q_m * nbytes,
                -nbytes,
                SkipExpert(layer_id=e.layer_id, expert_id=e.expert_id),
            )
        )
    return out


def _candidate_kv(
    obs: Observation,
    params: ControllerParams,
    page: KvPageState,
) -> list[tuple[float, float, Action]]:
    out: list[tuple[float, float, Action]] = []
    if page.pinned:
        return out
    idx = _tier_index(page.tier)
    if idx >= len(_TIER_ORDER) - 1:
        return out
    target = _TIER_ORDER[idx + 1]
    old_eps = obs.kv_tier_epsilons.get(page.tier.value, 0.0)
    new_eps = obs.kv_tier_epsilons.get(target.value, 1.0)
    delta_d = _kv_distortion(page.importance, new_eps) - _kv_distortion(page.importance, old_eps)
    old_b = float(obs.kv_bytes_by_tier.get(page.tier.value, page.bytes))
    new_b = float(obs.kv_bytes_by_tier.get(target.value, 0))
    freed = old_b - new_b
    if freed <= 0 and target != KvTier.EVICTED:
        return out
    if target == KvTier.EVICTED:
        freed = old_b
        value = obs.q_m * freed - params.v * params.hysteresis * delta_d
        density = value / freed if freed > 0 else value
        out.append(
            (
                density,
                -freed,
                EvictKV(seq_id=page.seq_id, layer_id=page.layer_id, page_id=page.page_id),
            )
        )
    else:
        value = obs.q_m * freed - params.v * params.hysteresis * delta_d
        density = value / freed if freed > 0 else value
        out.append(
            (
                density,
                -freed,
                RetierKV(
                    seq_id=page.seq_id,
                    layer_id=page.layer_id,
                    page_id=page.page_id,
                    target_tier=target,
                ),
            )
        )
    return out


def decide(obs: Observation, params: ControllerParams) -> list[Action]:
    """Greedy value-density selection under no-stall byte budget; then mandatory demotions."""
    candidates: list[tuple[float, float, Action]] = []
    for e in obs.experts:
        if e.layer_id != obs.layer_id:
            continue
        candidates.extend(_candidate_fetch(obs, params, e))
        candidates.extend(_candidate_demote(obs, params, e))
    for page in obs.kv_pages:
        if page.layer_id != obs.layer_id:
            continue
        candidates.extend(_candidate_kv(obs, params, page))

    # positive-density upgrades within PCIe slack budget
    bw = obs.pcie_bw_bytes_s
    byte_budget = bw * obs.slack_s if bw > 0 else 0.0
    upgrades = [c for c in candidates if c[1] > 0]
    upgrades.sort(key=lambda x: x[0], reverse=True)
    chosen: list[Action] = []
    used = 0.0
    for density, nbytes, action in upgrades:
        if density <= 0.0:
            break
        if used + nbytes > byte_budget:
            continue
        chosen.append(action)
        used += nbytes

    # demotions / retiers by density
    frees = [c for c in candidates if c[1] < 0]
    frees.sort(key=lambda x: x[0], reverse=True)
    for density, _nbytes, action in frees:
        if density <= 0.0 and obs.m_used <= obs.b_soft:
            continue
        chosen.append(action)

    # mandatory demotions if over hard cap
    projected = obs.m_used
    for action in chosen:
        if isinstance(action, (DemotePlane, SkipExpert)):
            projected -= obs.expert_bytes_per_plane
        elif isinstance(action, EvictKV):
            projected -= int(obs.kv_bytes_by_tier.get(KvTier.BF16.value, 0))
        elif isinstance(action, RetierKV):
            # approximate
            projected -= 1
        elif isinstance(action, FetchPlane):
            projected += obs.expert_bytes_per_plane

    if projected > obs.b_hard:
        # append cheapest remaining demotions
        extra = [c for c in frees if c[2] not in chosen]
        extra.sort(key=lambda x: x[1])  # most negative bytes first
        for _d, nbytes, action in extra:
            chosen.append(action)
            projected += int(nbytes)  # nbytes negative
            if projected <= obs.b_hard:
                break

    return chosen
