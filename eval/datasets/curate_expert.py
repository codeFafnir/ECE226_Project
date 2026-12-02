"""Curate the throughput_1k slice where a hot expert set and a cold CPU set separate."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def curate(rows: list[dict[str, object]], seed: int) -> list[dict[str, object]]:
    by: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by.setdefault(str(row["category"]), []).append(row)
    need = {"low_entropy": 48, "high_entropy": 24, "mixed": 24}
    missing = [name for name in need if len(by.get(name, [])) < need[name]]
    if missing:
        raise ValueError(f"throughput_1k cannot fill {missing}; counts { {k: len(v) for k, v in by.items()} }")
    low = sorted(by["low_entropy"], key=lambda r: (-len(r["prompt_ids"]), str(r["prompt_id"])))  # type: ignore[arg-type]
    rng = random.Random(seed)
    high = by["high_entropy"][:]
    mixed = by["mixed"][:]
    rng.shuffle(high)
    rng.shuffle(mixed)
    return low[:48] + high[:24] + mixed[:24]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()
    rows = [json.loads(ln) for ln in Path(args.src).read_text().splitlines() if ln.strip()]
    picked = curate(rows, 0)
    Path(args.dst).write_text("".join(json.dumps(r) + "\n" for r in picked))
    print(f"{args.dst}: {len(picked)}")


if __name__ == "__main__":
    main()
