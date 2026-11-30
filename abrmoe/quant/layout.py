"""Byte layout of one (expert, plane) row: gate_up + down quantized matrices, 16-byte aligned.

Shared by the bank writer, host/GPU pools, the dequant kernel and the vLLM plugin.
"""

from __future__ import annotations

import torch
from pydantic import BaseModel

ALIGN = 16


def _align(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


class PlaneRowLayout(BaseModel):
    hidden: int
    inter: int
    group_size: int

    model_config = {"frozen": True}

    @property
    def mats(self) -> dict[str, tuple[int, int]]:
        """name -> (out_features, in_features)."""
        return {"gu": (2 * self.inter, self.hidden), "dn": (self.hidden, self.inter)}

    def n_groups(self, name: str) -> int:
        return self.mats[name][1] // self.group_size

    def _sizes(self) -> list[tuple[str, int]]:
        out: list[tuple[str, int]] = []
        for name in ("gu", "dn"):
            o, i = self.mats[name]
            out.append((f"{name}_packed", o * i // 4))
        for name in ("gu", "dn"):
            o, _ = self.mats[name]
            out.append((f"{name}_scales", o * self.n_groups(name) * 2))
            out.append((f"{name}_zeros", o * self.n_groups(name)))
        return out

    @property
    def offsets(self) -> dict[str, tuple[int, int]]:
        res: dict[str, tuple[int, int]] = {}
        pos = 0
        for name, size in self._sizes():
            res[name] = (pos, size)
            pos = _align(pos + size)
        return res

    @property
    def row_bytes(self) -> int:
        last = list(self.offsets.values())[-1]
        return _align(last[0] + last[1])


class QuantMat(BaseModel):
    """One quantized matrix batch: packed [B,O,I//4] u8, scales [B,O,G] f16, zeros [B,O,G] u8."""

    packed: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor

    model_config = {"arbitrary_types_allowed": True, "frozen": True}


def pack_rows(layout: PlaneRowLayout, gu: QuantMat, dn: QuantMat) -> torch.Tensor:
    """Batched pack -> uint8 [B, row_bytes]."""
    b = gu.packed.shape[0]
    rows = torch.zeros(b, layout.row_bytes, dtype=torch.uint8, device=gu.packed.device)
    parts = {
        "gu_packed": gu.packed.reshape(b, -1),
        "dn_packed": dn.packed.reshape(b, -1),
        "gu_scales": gu.scales.to(torch.float16).contiguous().reshape(b, -1).view(torch.uint8),
        "dn_scales": dn.scales.to(torch.float16).contiguous().reshape(b, -1).view(torch.uint8),
        "gu_zeros": gu.zeros.to(torch.uint8).reshape(b, -1),
        "dn_zeros": dn.zeros.to(torch.uint8).reshape(b, -1),
    }
    for name, (off, size) in layout.offsets.items():
        if parts[name].shape[1] != size:
            raise ValueError(f"{name}: {parts[name].shape[1]} bytes != layout {size}")
        rows[:, off : off + size] = parts[name]
    return rows


def unpack_rows(layout: PlaneRowLayout, rows: torch.Tensor) -> tuple[QuantMat, QuantMat]:
    """uint8 [B, row_bytes] -> (gu, dn) QuantMat batches."""
    if rows.shape[1] != layout.row_bytes:
        raise ValueError(f"row width {rows.shape[1]} != {layout.row_bytes}")
    b = rows.shape[0]
    off = layout.offsets

    def seg(name: str) -> torch.Tensor:
        o, s = off[name]
        return rows[:, o : o + s]

    mats: list[QuantMat] = []
    for name in ("gu", "dn"):
        out_f, in_f = layout.mats[name]
        g = layout.n_groups(name)
        mats.append(
            QuantMat(
                packed=seg(f"{name}_packed").reshape(b, out_f, in_f // 4),
                scales=seg(f"{name}_scales").contiguous().view(torch.float16).reshape(b, out_f, g),
                zeros=seg(f"{name}_zeros").reshape(b, out_f, g),
            )
        )
    return mats[0], mats[1]
