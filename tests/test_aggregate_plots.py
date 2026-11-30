"""Aggregate + plots on a synthetic results tree."""

from __future__ import annotations

import json
from pathlib import Path

from eval.aggregate import aggregate
from eval.plots import plot_budget_curve


def _write(d: Path, doc: dict[str, object]) -> None:
    d.mkdir(parents=True)
    (d / ("quality.json" if "overall" in doc else "perf.json")).write_text(json.dumps(doc))


def test_aggregate_joins_quality_on_system_and_budget(tmp_path: Path) -> None:
    perf = {"perf": {"ttft_p50_ms": 1.0, "tpot_p50_ms": 2.0, "tokens_per_s": 30.0}}
    _write(tmp_path / "abr_abr_b16_qualitative_c4", perf)
    _write(tmp_path / "abr_abr_b24_throughput_1k_c1", perf)
    summ = {"mean_delta_nll": 0.1, "mean_top1_agreement": 0.9, "mean_kl": 0.05}
    _write(tmp_path / "abr_abr_b16_quality", {"overall": summ, "by_category": {"coding": {"mean_kl": 0.07}}})
    rows = aggregate(tmp_path)
    assert {(r.system, r.budget_gb, r.split, r.concurrency) for r in rows} == {
        ("abr_abr", 16, "qualitative", 4), ("abr_abr", 24, "throughput_1k", 1)
    }
    r16 = next(r for r in rows if r.budget_gb == 16)
    assert r16.mean_kl == 0.05 and r16.kl_by_category == {"coding": 0.07}
    assert next(r for r in rows if r.budget_gb == 24).mean_kl is None
    plot_budget_curve(rows, "tokens_per_s", "tok/s", "t", tmp_path / "p.png")
    assert (tmp_path / "p.png").exists()
