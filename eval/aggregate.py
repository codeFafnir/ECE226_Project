"""Aggregate bench/results into rows keyed by (system, budget_gb, split, concurrency).

Perf dirs are named {system}_b{budget}_{split}_c{concurrency}; quality dirs {system}_b{budget}_quality
(quality does not depend on split/concurrency, so it is joined on (system, budget)).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from pydantic import BaseModel

PERF_RE = re.compile(r"^(?P<system>.+)_b(?P<budget>\d+)_(?P<split>[a-z0-9_]+?)_c(?P<c>\d+)$")
QUALITY_RE = re.compile(r"^(?P<system>.+)_b(?P<budget>\d+)_quality$")


class Row(BaseModel):
    run_id: str
    system: str
    budget_gb: int
    split: str
    concurrency: int
    ttft_p50_ms: float | None
    tpot_p50_ms: float | None
    tokens_per_s: float | None
    mean_delta_nll: float | None
    mean_top1_agreement: float | None
    mean_kl: float | None
    kl_by_category: dict[str, float]


def _read(path: Path) -> dict[str, dict[str, float]]:
    return json.loads(path.read_text())


def aggregate(results_dir: Path) -> list[Row]:
    quality: dict[tuple[str, int], dict[str, dict[str, float]]] = {}
    for d in results_dir.iterdir():
        m = QUALITY_RE.match(d.name)
        if d.is_dir() and m and (d / "quality.json").exists():
            quality[(m["system"], int(m["budget"]))] = _read(d / "quality.json")
    rows: list[Row] = []
    for d in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        m = PERF_RE.match(d.name)
        if m is None or not (d / "perf.json").exists():
            continue
        perf = _read(d / "perf.json")["perf"]
        q = quality.get((m["system"], int(m["budget"])))
        overall = q["overall"] if q else {}
        rows.append(
            Row(
                run_id=d.name, system=m["system"], budget_gb=int(m["budget"]), split=m["split"],
                concurrency=int(m["c"]), ttft_p50_ms=perf.get("ttft_p50_ms"),
                tpot_p50_ms=perf.get("tpot_p50_ms"), tokens_per_s=perf.get("tokens_per_s"),
                mean_delta_nll=overall.get("mean_delta_nll"),
                mean_top1_agreement=overall.get("mean_top1_agreement"), mean_kl=overall.get("mean_kl"),
                kl_by_category={c: s["mean_kl"] for c, s in (q["by_category"].items() if q else [])},
            )
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = aggregate(Path(args.results_dir))
    Path(args.out).write_text(json.dumps([r.model_dump() for r in rows], indent=2))
    print(f"{args.out}: {len(rows)} rows")


if __name__ == "__main__":
    main()
