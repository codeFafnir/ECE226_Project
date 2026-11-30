"""Fill bench/results/probe.json on an Ada GPU pod."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch


def _write_probe(out: dict[str, object]) -> None:
    path = Path("bench/results/probe.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))


def main() -> None:
    out = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "cuda_host_register": False,
        "pin_cap_bytes": None,
        "o_direct": False,
        "pcie_h2d_gbs": None,
        "disk_gbs": None,
        "fp8_e4m3fn": False,
    }
    if not torch.cuda.is_available():
        _write_probe(out)
        return

    # pin probe
    try:
        t = torch.empty(64 << 20, dtype=torch.uint8, pin_memory=True)
        out["cuda_host_register"] = True
        del t
    except Exception as e:  # noqa: BLE001
        out["pin_error"] = str(e)

    # FP8
    try:
        x = torch.randn(8, 8, device="cuda").to(torch.float8_e4m3fn)
        out["fp8_e4m3fn"] = x.dtype == torch.float8_e4m3fn
    except Exception as e:  # noqa: BLE001
        out["fp8_error"] = str(e)

    # PCIe H2D
    host = torch.randn(256, 1024, 1024, dtype=torch.float16, pin_memory=True)
    dev = torch.empty_like(host, device="cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        dev.copy_(host, non_blocking=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    nbytes = host.numel() * host.element_size() * 10
    out["pcie_h2d_gbs"] = (nbytes / dt) / 1e9

    # O_DIRECT
    import os

    out["o_direct"] = hasattr(os, "O_DIRECT")

    _write_probe(out)
    print(out)


if __name__ == "__main__":
    main()
