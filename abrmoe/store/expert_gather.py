"""Fixed-launch expert placement for CUDA graph replay.

The grid is the slot count, not the miss count. Hits in this forward are marked
fresh and are not eviction victims. Replay reads the router's current ids.
"""

from __future__ import annotations

import torch

_TRITON = False
try:
    import triton
    import triton.language as tl

    _TRITON = True

    @triton.jit
    def _assign(
        topk,
        remap,
        slot_for_id,
        id_of_slot,
        usage,
        pinned,
        dirty,
        fresh,
        step,
        pin_evicts,
        n_pos,
        n_experts,
        n_slots,
        IDS_I64: tl.constexpr,
    ) -> None:
        tick = tl.atomic_add(step, 1) + 1
        huge = 4611686018427387904
        for s in range(n_slots):
            tl.store(fresh + s, 0)
        for pos in range(n_pos):
            eid = tl.load(topk + pos).to(tl.int32) if IDS_I64 else tl.load(topk + pos)
            if (eid >= 0) & (eid < n_experts):
                slot = tl.load(slot_for_id + eid)
                if slot >= 0:
                    tl.store(fresh + slot, 1)
                    tl.store(remap + pos, slot)
                    tl.store(usage + slot, tick)
            else:
                tl.store(remap + pos, n_slots)
        for pos in range(n_pos):
            eid = tl.load(topk + pos).to(tl.int32) if IDS_I64 else tl.load(topk + pos)
            if (eid >= 0) & (eid < n_experts):
                slot = tl.load(slot_for_id + eid)
                if slot >= 0:
                    tl.store(remap + pos, slot)
                else:
                    chosen = -1
                    found_free = 0
                    oldest_u = huge
                    oldest = -1
                    oldest_pin_u = huge
                    oldest_pin = -1
                    for s in range(n_slots):
                        if tl.load(fresh + s) == 0:
                            occ = tl.load(id_of_slot + s)
                            if found_free == 0:
                                if occ < 0:
                                    chosen = s
                                    found_free = 1
                                else:
                                    u = tl.load(usage + s)
                                    is_pin = tl.load(pinned + occ)
                                    if is_pin == 0:
                                        if u < oldest_u:
                                            oldest_u = u
                                            oldest = s
                                    if u < oldest_pin_u:
                                        oldest_pin_u = u
                                        oldest_pin = s
                    evict_pin = 0
                    if found_free == 0:
                        chosen = oldest
                    if chosen < 0:
                        if oldest_pin >= 0:
                            chosen = oldest_pin
                            evict_pin = 1
                    if chosen >= 0:
                        old = tl.load(id_of_slot + chosen)
                        if old >= 0:
                            tl.store(slot_for_id + old, -1)
                        tl.store(id_of_slot + chosen, eid)
                        tl.store(slot_for_id + eid, chosen)
                        tl.store(usage + chosen, tick)
                        tl.store(fresh + chosen, 1)
                        tl.store(dirty + chosen, 1)
                        tl.store(remap + pos, chosen)
                        if evict_pin == 1:
                            tl.atomic_add(pin_evicts, 1)
                    else:
                        tl.store(remap + pos, n_slots)

    @triton.jit
    def _copy_slots(
        src_gate,
        src_up,
        src_down,
        dst13,
        dst2,
        id_of_slot,
        dirty,
        elems_half,
        elems2,
        BLOCK: tl.constexpr,
    ) -> None:
        slot = tl.program_id(0)
        if tl.load(dirty + slot) == 0:
            return
        eid = tl.load(id_of_slot + slot).to(tl.int64)
        slot64 = tl.full((), slot, tl.int64)
        gate_src = eid * elems_half
        gate_dst = slot64 * (elems_half * 2)
        up_dst = gate_dst + elems_half
        start = 0
        while start < elems_half:
            offs = start + tl.arange(0, BLOCK)
            mask = offs < elems_half
            tl.store(dst13 + gate_dst + offs, tl.load(src_gate + gate_src + offs, mask=mask, other=0), mask=mask)
            tl.store(dst13 + up_dst + offs, tl.load(src_up + gate_src + offs, mask=mask, other=0), mask=mask)
            start += BLOCK
        down_src = eid * elems2
        down_dst = slot64 * elems2
        start = 0
        while start < elems2:
            offs = start + tl.arange(0, BLOCK)
            mask = offs < elems2
            tl.store(dst2 + down_dst + offs, tl.load(src_down + down_src + offs, mask=mask, other=0), mask=mask)
            start += BLOCK
        tl.store(dirty + slot, 0)
except ImportError:
    pass


def place_and_copy(
    topk_ids: torch.Tensor,
    slot_for_id: torch.Tensor,
    id_of_slot: torch.Tensor,
    usage: torch.Tensor,
    pinned: torch.Tensor,
    dirty: torch.Tensor,
    fresh: torch.Tensor,
    step: torch.Tensor,
    pin_evicts: torch.Tensor,
    src_gate: torch.Tensor,
    src_up: torch.Tensor,
    src_down: torch.Tensor,
    dst_w13: torch.Tensor,
    dst_w2: torch.Tensor,
    remap: torch.Tensor,
) -> None:
    if not _TRITON:
        raise RuntimeError("CUDA graph expert placement needs triton")
    flat = topk_ids.reshape(-1)
    n_pos = int(flat.shape[0])
    if n_pos > int(remap.shape[0]):
        raise RuntimeError(
            f"CUDA graph expert cache remap holds {int(remap.shape[0])} positions, forward has {n_pos}"
        )
    _assign[(1,)](
        flat,
        remap,
        slot_for_id,
        id_of_slot,
        usage,
        pinned,
        dirty,
        fresh,
        step,
        pin_evicts,
        n_pos,
        int(slot_for_id.shape[0]),
        int(id_of_slot.shape[0]),
        flat.dtype == torch.int64,
    )
    half = int(src_gate.shape[1] * src_gate.shape[2])
    _copy_slots[(int(id_of_slot.shape[0]),)](
        src_gate,
        src_up,
        src_down,
        dst_w13,
        dst_w2,
        id_of_slot,
        dirty,
        half,
        int(src_down.shape[1] * src_down.shape[2]),
        1024,
    )
