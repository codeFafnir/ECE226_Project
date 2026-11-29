"""Prefill two-slot double buffer (FreeToken wait/release/prefetch pattern)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from abrmoe.store.plane_pools import PlaneSlotPool


@dataclass
class PrefillDoubleBuffer:
    """Borrow two staging regions; overlap copy of layer i+1 with compute of layer i."""

    num_experts: int
    row_bytes: int
    device: torch.device
    buffers: list[torch.Tensor] = field(init=False)
    ready: list[bool] = field(init=False)
    layer_of: list[int | None] = field(init=False)

    def __post_init__(self) -> None:
        self.buffers = [
            torch.zeros((self.num_experts, self.row_bytes), dtype=torch.uint8, device=self.device)
            for _ in range(2)
        ]
        self.ready = [False, False]
        self.layer_of = [None, None]

    def prefetch(self, layer_id: int, host_rows: torch.Tensor, step: int) -> None:
        buf = step % 2
        self.buffers[buf].copy_(host_rows)
        self.layer_of[buf] = layer_id
        self.ready[buf] = True

    def wait(self, layer_id: int, step: int) -> torch.Tensor:
        buf = step % 2
        if self.layer_of[buf] != layer_id or not self.ready[buf]:
            raise RuntimeError(f"prefill buffer not ready for layer {layer_id}")
        return self.buffers[buf]

    def release(self, layer_id: int, step: int) -> None:
        buf = step % 2
        if self.layer_of[buf] == layer_id:
            self.ready[buf] = False


def hit_miss_split(
    slot_for_id_row: torch.Tensor,
    stable_from: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (hit_expert_ids, miss_expert_ids) from a FreeToken-style slot row."""
    e = torch.arange(slot_for_id_row.numel(), device=slot_for_id_row.device)
    hit = slot_for_id_row >= stable_from
    return e[hit], e[~hit]


def gather_hits_to_stage(
    pool: PlaneSlotPool,
    layer_id: int,
    hit_experts: torch.Tensor,
    stage: torch.Tensor,
) -> None:
    for e in hit_experts.tolist():
        s = int(pool.slot_for_id[layer_id, e].item())
        if s >= 0:
            stage[e] = pool.bank[s]
