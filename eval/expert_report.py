"""Assemble the 96-prompt zipcache versus expert-cache report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

COUNTERS = (
    "demotes", "slot_evictions", "pull_hits", "pull_misses",
    "prefetch_issued", "prefetch_hits", "prefetch_late", "bytes_pcie",
)
ZERO = {name: 0 for name in COUNTERS}


def arm_perf(out_dir: Path, arm: str) -> dict[str, object]:
    perf: dict[str, object] = {}
    for c in ("1", "3"):
        path = out_dir / arm / "perf" / f"c{c}" / "perf.json"
        perf[c] = json.loads(path.read_text())["perf"]
    return perf


def failures(abr: dict[str, int]) -> list[str]:
    bad: list[str] = []
    if abr["pull_misses"] <= 0 and abr["pull_hits"] <= 0:
        bad.append("abr recorded no pulls")
    if abr["prefetch_issued"] <= 0:
        bad.append("abr prefetch_issued == 0")
    if abr["prefetch_hits"] > abr["prefetch_issued"]:
        bad.append("abr prefetch hits exceed issued")
    return bad


def build(curated: Path, out_dir: Path, stats: Path) -> dict[str, object]:
    prompts = [json.loads(ln) for ln in curated.read_text().splitlines() if ln.strip()]
    quality = json.loads((out_dir / "zipcache_4.5_abr" / "quality" / "quality.json").read_text())
    abr_stats = json.loads(stats.read_text())
    counters = {name: int(abr_stats[name]) for name in COUNTERS}
    return {
        "model": "AIDC-AI/Marco-Nano-Instruct",
        "split": "throughput_1k_expert",
        "prompts": len(prompts),
        "quality_sample": {
            "seed": 0,
            "n_sequences": quality["overall"]["n_sequences"],
            "n_tokens": quality["overall"]["n_tokens"],
            "low_entropy": 48,
            "high_entropy": 24,
            "mixed": 24,
        },
        "arms": {
            "zipcache_4.5": {
                "hi_bits": 8,
                "lo_bits": 4,
                "target_bits": 4.5,
                "experts": "gpu",
                "perf": arm_perf(out_dir, "zipcache_4.5"),
                **ZERO,
            },
            "zipcache_4.5_abr": {
                "hi_bits": 8,
                "lo_bits": 4,
                "target_bits": 4.5,
                "experts_per_layer": int(abr_stats.get("slots", 32)),
                "perf": arm_perf(out_dir, "zipcache_4.5_abr"),
                "quality": quality,
                **counters,
            },
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--curated", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--dest", required=True)
    args = ap.parse_args()
    report = build(Path(args.curated), Path(args.out_dir), Path(args.stats))
    abr = report["arms"]["zipcache_4.5_abr"]
    bad = failures({name: int(abr[name]) for name in COUNTERS})  # type: ignore[index]
    Path(args.dest).write_text(json.dumps(report, indent=2) + "\n")
    if bad:
        raise SystemExit("FAIL " + "; ".join(bad))
    print(f"PASS {args.dest}")


if __name__ == "__main__":
    main()
