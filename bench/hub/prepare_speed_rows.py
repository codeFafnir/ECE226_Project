"""Resolve SPEED-Bench turns, skipping rows whose source is the gated cais/hle dataset."""

from __future__ import annotations

import os
from pathlib import Path

from specdec_bench.datasets.speed import SPEEDBench

HLE = "cais/hle"
CONFIGS = ("qualitative", "throughput_1k", "throughput_8k")


def _load_without_hle(orig):
    def _load(self, name):
        ds = orig(self, name)
        keep = [i for i, src in enumerate(ds["source"]) if HLE not in str(src)]
        print(f"{name}: kept {len(keep)} dropped {len(ds) - len(keep)} gated {HLE}", flush=True)
        return ds.select(keep)

    return _load


def main() -> None:
    big = Path(os.environ["BIG"])
    SPEEDBench._load_dataset = _load_without_hle(SPEEDBench._load_dataset)
    for cfg in CONFIGS:
        dest = big / "speedbench" / "speed" / cfg
        out = dest / "test.parquet"
        if out.is_file() and out.stat().st_size > 0:
            print(f"have {out}", flush=True)
            continue
        SPEEDBench.prepare_data(output_dir=dest, config_name=cfg)
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
