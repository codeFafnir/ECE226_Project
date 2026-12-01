"""GPU plane slot pools — FreeToken OffloadMoeCache slot-map semantics (Torch)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class PlaneSlotPool:
    """One pool per plane (P0/P1/P2). Unified across layers.

    State mirrors FreeToken: slot_for_id [L,E], id_of_slot [cache_size], usage, step.
    Flat id = layer * num_experts + expert.
    """

    num_layers: int
    num_experts: int
    cache_size: int
    row_bytes: int
    device: torch.device
    slot_for_id: torch.Tensor = field(init=False)
    id_of_slot: torch.Tensor = field(init=False)
    usage: torch.Tensor = field(init=False)
    step: torch.Tensor = field(init=False)
    bank: torch.Tensor = field(init=False)
    evictions: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.slot_for_id = torch.full(
            (self.num_layers, self.num_experts), -1, dtype=torch.int32, device=self.device
        )
        self.id_of_slot = torch.full(
            (self.cache_size,), -1, dtype=torch.int32, device=self.device
        )
        self.usage = torch.zeros((self.cache_size,), dtype=torch.int64, device=self.device)
        self.step = torch.zeros((), dtype=torch.int64, device=self.device)
        self.bank = torch.zeros(
            (self.cache_size, self.row_bytes), dtype=torch.uint8, device=self.device
        )

    def flat_id(self, layer_id: int, expert_id: int) -> int:
        return layer_id * self.num_experts + expert_id

    def ensure(
        self, layer_id: int, expert_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """LRU ensure; rewrite expert_ids to slots in-place copy.

        Returns (slots, src_expert_ids for misses, dest_slots for misses).
        """
        self.step += 1
        slots = torch.empty_like(expert_ids)
        miss_src: list[int] = []
        miss_dst: list[int] = []
        flat_experts = expert_ids.reshape(-1).tolist()
        out_slots: list[int] = []
        for e in flat_experts:
            s = int(self.slot_for_id[layer_id, e].item())
            if s >= 0:
                self.usage[s] = self.step
                out_slots.append(s)
            else:
                # evict LRU among unused-or-oldest
                victim = int(torch.argmin(self.usage).item())
                old = int(self.id_of_slot[victim].item())
                if old >= 0:
                    old_l, old_e = divmod(old, self.num_experts)
                    self.slot_for_id[old_l, old_e] = -1
                    self.evictions += 1
                fid = self.flat_id(layer_id, e)
                self.id_of_slot[victim] = fid
                self.slot_for_id[layer_id, e] = victim
                self.usage[victim] = self.step
                miss_src.append(e)
                miss_dst.append(victim)
                out_slots.append(victim)
        slots = torch.tensor(out_slots, dtype=torch.int32, device=self.device).view_as(expert_ids)
        src = torch.tensor(miss_src, dtype=torch.int32, device=self.device)
        dst = torch.tensor(miss_dst, dtype=torch.int32, device=self.device)
        return slots, src, dst

    def copy_rows(self, dest_slots: torch.Tensor, rows: torch.Tensor) -> None:
        """rows [N, row_bytes] into dest_slots."""
        self.bank[dest_slots.long()] = rows.to(self.device)

    def rebuild(self, cache_size: int) -> None:
        """In-place resize; cold start (FreeToken rebuild semantics)."""
        if cache_size < 1:
            raise ValueError(f"cache_size must be >= 1, got {cache_size}")
        self.cache_size = cache_size
        self.slot_for_id.fill_(-1)
        self.id_of_slot = torch.full(
            (cache_size,), -1, dtype=torch.int32, device=self.device
        )
        self.usage = torch.zeros((cache_size,), dtype=torch.int64, device=self.device)
        self.bank = torch.zeros(
            (cache_size, self.row_bytes), dtype=torch.uint8, device=self.device
        )
        self.step.zero_()


@dataclass
class MultiPlanePools:
    pools: list[PlaneSlotPool]  # index = plane id

    @property
    def rung(self) -> torch.Tensor:
        """[L, E] effective rung: leading run of planes resident in their pools."""
        resident = torch.stack([(p.slot_for_id >= 0) for p in self.pools]).to(torch.int32)
        return resident.cumprod(dim=0).sum(dim=0).to(torch.int32)

    @staticmethod
    def create(
        num_layers: int,
        num_experts: int,
        cache_sizes: list[int],
        row_bytes: int,
        device: torch.device,
    ) -> MultiPlanePools:
        pools = [
            PlaneSlotPool(num_layers, num_experts, cs, row_bytes, device) for cs in cache_sizes
        ]
        return MultiPlanePools(pools=pools)

    def demote(self, layer_id: int, expert_id: int, plane: int) -> None:
        """Free top plane slot without data movement."""
        cur = int(self.rung[layer_id, expert_id].item())
        if plane != cur - 1:
            raise ValueError("can only demote top plane")
        pool = self.pools[plane]
        s = int(pool.slot_for_id[layer_id, expert_id].item())
        if s >= 0:
            pool.slot_for_id[layer_id, expert_id] = -1
            pool.id_of_slot[s] = -1
            pool.usage[s] = 0
