"""Phase 8–9: simulator + executor integration."""

from __future__ import annotations

import torch

from abrmoe.policy.controller import decide
from abrmoe.policy.types import ControllerParams, ExpertState, FetchPlane, Observation
from abrmoe.sim.simulator import SimConfig, run_sim
from abrmoe.store.plane_pools import MultiPlanePools
from abrmoe.stream.executor import StreamExecutor, make_host_banks


def test_sim_abr_runs() -> None:
    r = run_sim(
        SimConfig(
            num_layers=2,
            num_experts=8,
            steps=16,
            expert_bytes_per_plane=1000,
            b_soft=5000,
            b_hard=8000,
            pcie_bw=1e9,
            disk_bw=1e8,
            v=1.0,
            hysteresis=1.2,
            policy="abr",
        ),
        seed=0,
    )
    assert r.actions >= 0
    assert r.bytes_moved >= 0


def test_executor_fetch_demote() -> None:
    device = torch.device("cpu")
    pools = MultiPlanePools.create(1, 4, [4, 4, 4], 8, device)
    hosts = make_host_banks(3, 4, 8, pin=False)
    for h in hosts:
        h.fill_(7)
    ex = StreamExecutor(
        pools=pools,
        host_banks=hosts,
        disk_stores=[None, None, None],
        kv=None,
        pcie_bw_bytes_s=1e9,
        disk_bw_bytes_s=1e8,
    )
    ex.apply(
        [
            FetchPlane(layer_id=0, expert_id=1, plane=0, source="host"),
            FetchPlane(layer_id=0, expert_id=1, plane=1, source="host"),
        ]
    )
    assert int(pools.rung[0, 1]) == 2
    assert ex.stats.fetches >= 1
