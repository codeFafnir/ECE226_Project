"""P5 microbenchmark: Triton vs torch dequant of expert rows on the GPU, plus parity against the torch path."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from abrmoe.kernels.dequant import dequant_rows_prefix, dequant_rows_prefix_triton, triton_available
from abrmoe.quant.expert_planes import build_batched_planes
from abrmoe.quant.layout import PlaneRowLayout, pack_rows


def _time(fn, iters: int) -> float:  # type: ignore[no-untyped-def]
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-experts", type=int, required=True)
    ap.add_argument("--iters", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not (torch.cuda.is_available() and triton_available()):
        raise SystemExit("needs CUDA + triton")
    dev = torch.device("cuda")
    lay = PlaneRowLayout(hidden=2048, inter=768, group_size=128)
    n = args.n_experts
    g = torch.Generator(device="cpu").manual_seed(0)
    wg = torch.randn(n, 2 * 768, 2048, generator=g) * 0.02
    wd = torch.randn(n, 2048, 768, generator=g) * 0.02
    hg = torch.eye(2048).expand(n, 2048, 2048).contiguous()
    hd = torch.eye(768).expand(n, 768, 768).contiguous()
    bg, bd = build_batched_planes(wg.to(dev), hg.to(dev), 128), build_batched_planes(wd.to(dev), hd.to(dev), 128)
    rows = [pack_rows(lay, bg.planes[p], bd.planes[p]).to(dev) for p in range(3)]
    result: dict[str, float] = {}
    for rung in (1, 2, 3):
        rungs = torch.full((n,), rung, dtype=torch.int32, device=dev)
        gu_t, dn_t = dequant_rows_prefix(lay, rows, rungs, torch.bfloat16)
        gu_k, dn_k = dequant_rows_prefix_triton(lay, rows, rungs, torch.bfloat16)
        result[f"max_abs_err_rung{rung}"] = max((gu_t.float() - gu_k.float()).abs().max().item(),
                                                (dn_t.float() - dn_k.float()).abs().max().item())
        result[f"torch_ms_rung{rung}"] = _time(lambda: dequant_rows_prefix(lay, rows, rungs, torch.bfloat16), args.iters)
        result[f"triton_ms_rung{rung}"] = _time(lambda: dequant_rows_prefix_triton(lay, rows, rungs, torch.bfloat16), args.iters)
    args.out.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
