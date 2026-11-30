"""P5: dequant kernel parity (torch path on CPU always; Triton path only on a CUDA+triton host)."""

from __future__ import annotations

import pytest
import torch

from abrmoe.kernels.dequant import (
    dequant_rows_prefix,
    dequant_rows_prefix_triton,
    triton_available,
)
from abrmoe.quant.expert_planes import build_batched_planes, dequant_prefix_batched
from abrmoe.quant.layout import PlaneRowLayout, pack_rows


def _rows(n: int = 5) -> tuple[PlaneRowLayout, list[torch.Tensor], list, list]:
    lay = PlaneRowLayout(hidden=64, inter=32, group_size=32)
    torch.manual_seed(3)
    wg = torch.randn(n, 64, 64) * 0.05
    wd = torch.randn(n, 64, 32) * 0.05
    hg = torch.eye(64).expand(n, 64, 64).contiguous()
    hd = torch.eye(32).expand(n, 32, 32).contiguous()
    bg = build_batched_planes(wg, hg, 32)
    bd = build_batched_planes(wd, hd, 32)
    rows = [pack_rows(lay, bg.planes[p], bd.planes[p]) for p in range(3)]
    return lay, rows, bg.planes, bd.planes


def test_dequant_prefix_matches_reference_per_rung() -> None:
    lay, rows, pg, pd = _rows()
    rungs = torch.tensor([1, 2, 3, 2, 1])
    gu, dn = dequant_rows_prefix(lay, rows, rungs, torch.float32)
    for i, r in enumerate(rungs.tolist()):
        ref_g = dequant_prefix_batched(pg, r, 32)[i]
        ref_d = dequant_prefix_batched(pd, r, 32)[i]
        assert torch.allclose(gu[i], ref_g, atol=1e-6)
        assert torch.allclose(dn[i], ref_d, atol=1e-6)


@pytest.mark.skipif(not triton_available(), reason="needs CUDA + triton")
def test_triton_matches_torch() -> None:
    lay, rows, _, _ = _rows(8)
    rungs = torch.tensor([1, 2, 3, 1, 2, 3, 1, 3])
    dev_rows = [r.cuda() for r in rows]
    ref = dequant_rows_prefix(lay, dev_rows, rungs.cuda(), torch.float32)
    got = dequant_rows_prefix_triton(lay, dev_rows, rungs.cuda(), torch.float32)
    for a, b in zip(ref, got):
        assert torch.allclose(a, b, atol=1e-5)
