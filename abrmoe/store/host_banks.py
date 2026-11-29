"""Pinned host plane banks + optional disk O_DIRECT reader (FreeToken-inspired)."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from pydantic import BaseModel, Field


class HostBankSpec(BaseModel):
    name: str
    num_rows: int = Field(gt=0)
    row_bytes: int = Field(gt=0)

    model_config = {"frozen": True}


def alloc_host_bank(spec: HostBankSpec, pin: bool) -> torch.Tensor:
    """Allocate [num_rows, row_bytes] uint8 host tensor; pin_memory when requested."""
    t = torch.empty((spec.num_rows, spec.row_bytes), dtype=torch.uint8, pin_memory=pin)
    return t


def write_rows(bank: torch.Tensor, row_ids: torch.Tensor, payloads: torch.Tensor) -> None:
    """Copy payloads [N, row_bytes] into bank rows row_ids [N]."""
    if row_ids.numel() != payloads.shape[0]:
        raise ValueError("row_ids / payloads mismatch")
    bank[row_ids.long()] = payloads


def read_rows(bank: torch.Tensor, row_ids: torch.Tensor) -> torch.Tensor:
    return bank[row_ids.long()].clone()


class DiskPlaneStore:
    """Row-major plane file: each row is fixed width, O_DIRECT when available."""

    def __init__(self, path: Path, num_rows: int, row_bytes: int, use_odirect: bool) -> None:
        self.path = path
        self.num_rows = num_rows
        self.row_bytes = row_bytes
        self.use_odirect = use_odirect and hasattr(os, "O_DIRECT")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with open(path, "wb") as f:
                f.truncate(num_rows * row_bytes)

    def write_row(self, row_id: int, data: bytes) -> None:
        if len(data) != self.row_bytes:
            raise ValueError("row size mismatch")
        with open(self.path, "r+b") as f:
            f.seek(row_id * self.row_bytes)
            f.write(data)

    def read_rows_into(self, row_ids: list[int], dest: torch.Tensor) -> None:
        """Read rows into dest [N, row_bytes] uint8 CPU tensor."""
        if dest.shape != (len(row_ids), self.row_bytes):
            raise ValueError("dest shape mismatch")
        flags = os.O_RDONLY
        if self.use_odirect:
            flags |= os.O_DIRECT  # type: ignore[attr-defined]
        try:
            fd = os.open(self.path, flags)
        except OSError:
            fd = os.open(self.path, os.O_RDONLY)
        try:
            for i, rid in enumerate(row_ids):
                os.lseek(fd, rid * self.row_bytes, os.SEEK_SET)
                buf = os.read(fd, self.row_bytes)
                if len(buf) != self.row_bytes:
                    raise RuntimeError(f"short read row {rid}")
                dest[i] = torch.frombuffer(bytearray(buf), dtype=torch.uint8)
        finally:
            os.close(fd)
