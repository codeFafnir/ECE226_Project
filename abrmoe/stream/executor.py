"""Side-effecting executor: applies controller Actions to plane pools + KV manager."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from abrmoe.kv.manager import MixedKVManager
from abrmoe.policy.types import (
    Action,
    DemotePlane,
    EvictKV,
    FetchPlane,
    PromoteHost,
    RefinePlane,
    RetierKV,
    SkipExpert,
)
from abrmoe.store.host_banks import DiskPlaneStore, HostBankSpec, alloc_host_bank
from abrmoe.store.plane_pools import MultiPlanePools


@dataclass
class StreamStats:
    bytes_pcie: int = 0
    bytes_disk: int = 0
    stall_s: float = 0.0
    fetches: int = 0
    demotes: int = 0
    kv_retiers: int = 0
    kv_evicts: int = 0


@dataclass
class StreamExecutor:
    pools: MultiPlanePools
    host_banks: list[torch.Tensor]  # per plane [L*E, row_bytes]
    disk_stores: list[DiskPlaneStore | None]
    kv: MixedKVManager | None
    pcie_bw_bytes_s: float
    disk_bw_bytes_s: float
    stats: StreamStats = field(default_factory=StreamStats)

    def apply(self, actions: list[Action]) -> None:
        for a in actions:
            if isinstance(a, FetchPlane) or isinstance(a, RefinePlane):
                self._fetch(a.layer_id, a.expert_id, a.plane, getattr(a, "source", "host"))
            elif isinstance(a, DemotePlane):
                self.pools.demote(a.layer_id, a.expert_id, a.plane)
                self.stats.demotes += 1
            elif isinstance(a, SkipExpert):
                while int(self.pools.rung[a.layer_id, a.expert_id].item()) > 0:
                    plane = int(self.pools.rung[a.layer_id, a.expert_id].item()) - 1
                    self.pools.demote(a.layer_id, a.expert_id, plane)
                self.stats.demotes += 1
            elif isinstance(a, PromoteHost):
                self._promote(a.layer_id, a.expert_id, a.plane)
            elif isinstance(a, RetierKV):
                if self.kv is None:
                    continue
                self.kv.retier(a.page_id, a.target_tier)
                self.stats.kv_retiers += 1
            elif isinstance(a, EvictKV):
                if self.kv is None:
                    continue
                self.kv.evict(a.page_id)
                self.stats.kv_evicts += 1

    def _row_index(self, layer_id: int, expert_id: int) -> int:
        return layer_id * self.pools.rung.shape[1] + expert_id

    def _fetch(self, layer_id: int, expert_id: int, plane: int, source: str) -> None:
        pool = self.pools.pools[plane]
        ids = torch.tensor([expert_id], dtype=torch.int32, device=pool.device)
        _slots, src, dst = pool.ensure(layer_id, ids)
        if src.numel() == 0:
            # already resident; still bump rung if needed
            cur = int(self.pools.rung[layer_id, expert_id].item())
            self.pools.set_rung(layer_id, expert_id, max(cur, plane + 1))
            return
        row_id = self._row_index(layer_id, expert_id)
        row_bytes = pool.row_bytes
        if source == "disk" and self.disk_stores[plane] is not None:
            dest = torch.empty((1, row_bytes), dtype=torch.uint8)
            assert self.disk_stores[plane] is not None
            self.disk_stores[plane].read_rows_into([row_id], dest)
            self.stats.bytes_disk += row_bytes
            if self.disk_bw_bytes_s > 0:
                self.stats.stall_s += row_bytes / self.disk_bw_bytes_s
            # also stage to host
            self.host_banks[plane][row_id] = dest[0]
            payload = dest
        else:
            payload = self.host_banks[plane][row_id : row_id + 1].clone()
        # H2D
        pool.copy_rows(dst, payload)
        self.stats.bytes_pcie += row_bytes
        if self.pcie_bw_bytes_s > 0:
            self.stats.stall_s += row_bytes / self.pcie_bw_bytes_s
        self.pools.set_rung(layer_id, expert_id, max(int(self.pools.rung[layer_id, expert_id]), plane + 1))
        self.stats.fetches += 1

    def _promote(self, layer_id: int, expert_id: int, plane: int) -> None:
        if self.disk_stores[plane] is None:
            return
        row_id = self._row_index(layer_id, expert_id)
        dest = torch.empty((1, self.pools.pools[plane].row_bytes), dtype=torch.uint8)
        self.disk_stores[plane].read_rows_into([row_id], dest)
        self.host_banks[plane][row_id] = dest[0]
        self.stats.bytes_disk += dest.numel()


def make_host_banks(
    num_planes: int, num_rows: int, row_bytes: int, pin: bool
) -> list[torch.Tensor]:
    return [
        alloc_host_bank(HostBankSpec(name=f"p{p}", num_rows=num_rows, row_bytes=row_bytes), pin)
        for p in range(num_planes)
    ]
