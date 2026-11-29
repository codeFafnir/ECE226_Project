from __future__ import annotations

from pathlib import Path

import torch

from abrmoe.quant.bank_writer import BankWriteSpec, write_plane_bank
from abrmoe.store.plane_pools import MultiPlanePools
from abrmoe.store.prefill import PrefillDoubleBuffer, hit_miss_split


def test_prefill_overlap_api() -> None:
    buf = PrefillDoubleBuffer(4, 8, torch.device("cpu"))
    rows = torch.arange(4 * 8, dtype=torch.uint8).view(4, 8)
    buf.prefetch(0, rows, 0)
    got = buf.wait(0, 0)
    assert torch.equal(got, rows)
    buf.release(0, 0)


def test_hit_miss() -> None:
    row = torch.tensor([-1, 5, 2, -1], dtype=torch.int32)
    hit, miss = hit_miss_split(row, stable_from=3)
    assert hit.tolist() == [1]
    assert set(miss.tolist()) == {0, 2, 3}


def test_bank_writer(tmp_path: Path) -> None:
    spec = BankWriteSpec(out_dir=str(tmp_path), num_layers=1, num_experts=2, row_bytes=16, alignment=4096)
    rows = torch.zeros(2, 16, dtype=torch.uint8)
    path = write_plane_bank(spec, 0, rows)
    assert path.exists()
    assert path.stat().st_size >= 4096
