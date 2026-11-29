"""Write aligned plane banks [L*E, row_bytes] (FTW-like)."""

from __future__ import annotations

from pathlib import Path

import torch
from pydantic import BaseModel, Field


class BankWriteSpec(BaseModel):
    out_dir: str
    num_layers: int = Field(gt=0)
    num_experts: int = Field(gt=0)
    row_bytes: int = Field(gt=0)
    alignment: int = Field(gt=0)

    model_config = {"frozen": True}


def align_up(n: int, alignment: int) -> int:
    return (n + alignment - 1) // alignment * alignment


def write_plane_bank(
    spec: BankWriteSpec,
    plane: int,
    rows: torch.Tensor,
) -> Path:
    """rows [L*E, row_bytes] uint8 → plane_{p}.bin (+ sidecar meta)."""
    expected = spec.num_layers * spec.num_experts
    if rows.shape != (expected, spec.row_bytes):
        raise ValueError(f"rows shape {tuple(rows.shape)} != {(expected, spec.row_bytes)}")
    out = Path(spec.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"plane_{plane}.bin"
    blob = rows.contiguous().cpu().numpy().tobytes()
    pad = align_up(len(blob), spec.alignment) - len(blob)
    with path.open("wb") as f:
        f.write(blob)
        if pad:
            f.write(b"\0" * pad)
    meta = out / f"plane_{plane}.meta.json"
    meta.write_text(
        BankWriteSpec(
            out_dir=spec.out_dir,
            num_layers=spec.num_layers,
            num_experts=spec.num_experts,
            row_bytes=spec.row_bytes,
            alignment=spec.alignment,
        ).model_dump_json(indent=2)
    )
    return path
