"""Aggregate bench/results/*/summary.json into a table JSON."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel


class Row(BaseModel):
    run_id: str
    system: str
    mean_kl: float | None
    tokens_per_s: float | None
    e2e_p50_ms: float | None


def aggregate(results_dir: Path) -> list[Row]:
    rows: list[Row] = []
    for summary in sorted(results_dir.glob("*/summary.json")):
        data = json.loads(summary.read_text())
        cfg = data.get("config", {})
        kl = data.get("kl", {})
        perf = data.get("perf", {})
        rows.append(
            Row(
                run_id=cfg.get("run_id", summary.parent.name),
                system=cfg.get("system", "?"),
                mean_kl=kl.get("mean_kl"),
                tokens_per_s=perf.get("tokens_per_s"),
                e2e_p50_ms=perf.get("e2e_p50_ms"),
            )
        )
    return rows


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="bench/results")
    ap.add_argument("--out", default="bench/results/aggregate.json")
    args = ap.parse_args()
    rows = aggregate(Path(args.results_dir))
    Path(args.out).write_text(json.dumps([r.model_dump() for r in rows], indent=2))
    print(args.out)


if __name__ == "__main__":
    main()
