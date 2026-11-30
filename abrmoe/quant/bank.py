"""On-disk nested plane bank: plane_{p}.bin memmaps [L*E, row_bytes] + meta/epsilon/signs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel

from abrmoe.quant.layout import PlaneRowLayout

NUM_PLANES = 3


class BankMeta(BaseModel):
    num_layers: int
    num_experts: int
    hidden: int
    inter: int
    group_size: int
    input_block: int
    seed: int
    row_bytes: int

    model_config = {"frozen": True}

    @property
    def layout(self) -> PlaneRowLayout:
        return PlaneRowLayout(hidden=self.hidden, inter=self.inter, group_size=self.group_size)


def layer_signs(meta: BankMeta, layer: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-layer random signs for the hidden (gate/up input) and intermediate (down input) bases."""
    from abrmoe.quant.hadamard import random_signs

    sh = random_signs(meta.hidden, meta.seed + 2 * layer, device, torch.float32)
    si = random_signs(meta.inter, meta.seed + 2 * layer + 1, device, torch.float32)
    return sh, si


class PlaneBank:
    def __init__(self, out_dir: Path, meta: BankMeta, mode: str) -> None:
        if mode not in ("w+", "r+", "r", "c"):
            raise ValueError(f"mode {mode}")
        self.out_dir = out_dir
        self.meta = meta
        out_dir.mkdir(parents=True, exist_ok=True)
        shape = (meta.num_layers * meta.num_experts, meta.row_bytes)
        self.maps = [
            np.memmap(out_dir / f"plane_{p}.bin", dtype=np.uint8, mode=mode, shape=shape)
            for p in range(NUM_PLANES)
        ]

    @staticmethod
    def create(out_dir: Path, meta: BankMeta) -> PlaneBank:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "meta.json").write_text(meta.model_dump_json(indent=2))
        return PlaneBank(out_dir, meta, "w+")

    @staticmethod
    def open(out_dir: Path, mode: str) -> PlaneBank:
        meta = BankMeta.model_validate_json((out_dir / "meta.json").read_text())
        return PlaneBank(out_dir, meta, mode)

    def _slice(self, layer: int) -> slice:
        e = self.meta.num_experts
        return slice(layer * e, (layer + 1) * e)

    def write_layer(self, layer: int, plane: int, rows: torch.Tensor) -> None:
        exp = (self.meta.num_experts, self.meta.row_bytes)
        if tuple(rows.shape) != exp:
            raise ValueError(f"rows {tuple(rows.shape)} != {exp}")
        self.maps[plane][self._slice(layer)] = rows.cpu().numpy()

    def read_layer(self, layer: int, plane: int) -> torch.Tensor:
        return torch.from_numpy(np.array(self.maps[plane][self._slice(layer)]))

    def flush(self) -> None:
        for m in self.maps:
            m.flush()
