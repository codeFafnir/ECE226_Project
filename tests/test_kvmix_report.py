"""Report aggregation on a synthetic results tree."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.kvmix_report import (
    arm_row,
    bootstrap_ci,
    hypothesis_checks,
    native_bits,
    paired_diff,
    realized_bits,
    render_markdown,
)
from kvmix.quant import effective_bits


def _write_arm(root: Path, arm: str, deltas: list[float], niah: list[bool], meta: dict[str, object] | None) -> Path:
    d = root / arm
    (d / "quality").mkdir(parents=True)
    rows = [
        {"prompt_id": f"doc{i}", "category": "doc8192", "n_tokens": 100, "nll_ref": 2.0,
         "nll_student": 2.0 + x, "top1_agreement": 0.9, "mean_kl": abs(x)}
        for i, x in enumerate(deltas)
    ]
    (d / "quality" / "quality.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "niah.jsonl").write_text(
        "".join(
            json.dumps({"prompt_id": f"n{i}", "length": 8192, "depth": 0.5, "answer": "1", "output": "1", "correct": c}) + "\n"
            for i, c in enumerate(niah)
        )
    )
    if meta is not None:
        (d / "arm.json").write_text(json.dumps(meta))
    (d / "DONE").touch()
    return d


def test_bootstrap_ci_brackets_mean() -> None:
    ci = bootstrap_ci([0.0, 1.0, 2.0, 3.0, 4.0] * 4, 0)
    assert ci.lo <= ci.mean <= ci.hi and ci.mean == pytest.approx(2.0)
    with pytest.raises(ValueError):
        bootstrap_ci([], 0)


def test_paired_diff_uses_common_docs() -> None:
    d = paired_diff({"a": 1.0, "b": 2.0, "c": 5.0}, {"a": 2.0, "b": 3.0}, 0)
    assert d.mean == pytest.approx(-1.0) and d.hi == pytest.approx(-1.0)


def test_native_bits() -> None:
    assert native_bits("native_auto") == 16.0
    assert native_bits("native_int4_skip4") == pytest.approx((4 * 16 + 24 * effective_bits(4, 128)) / 28)
    assert native_bits("native_unknown") is None


def test_realized_bits_uses_last_line_per_request_and_ignores_short(tmp_path: Path) -> None:
    lines = [
        {"key": 1, "seq_len": 4096, "new": 20, "hi": 0, "lo": 0},
        {"key": 1, "seq_len": 8192, "new": 20, "hi": 100, "lo": 380},
        {"key": 2, "seq_len": 512, "new": 10, "hi": 0, "lo": 0},
        {"key": 1, "seq_len": 512, "new": 10, "hi": 0, "lo": 0},  # key reuse: new request, too short
    ]
    p = tmp_path / "s.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in lines))
    expected = (16.0 * 20 + effective_bits(4, 128) * 100 + effective_bits(2, 128) * 380) / 500
    assert realized_bits(p, 4, 2) == pytest.approx(expected)
    assert realized_bits(tmp_path / "missing.jsonl", 4, 2) is None


def test_arm_row_and_checks(tmp_path: Path) -> None:
    meta = {"selector": "zipcache", "hi_bits": 4, "lo_bits": 2, "hi_frac": 0.25}
    _write_arm(tmp_path, "kvmix_zipcache_b2.5", [0.01] * 6, [True, True, False], meta)
    _write_arm(tmp_path, "kvmix_uniform_b2.5", [0.05] * 6, [True, False, False], {**meta, "selector": "uniform"})
    _write_arm(tmp_path, "kvmix_uniform4", [0.02, 0.021] * 3, [True], {**meta, "selector": "uniform"})
    _write_arm(tmp_path, "native_int4_per_token_head", [0.021, 0.02] * 3, [True], None)
    row = arm_row(tmp_path / "kvmix_zipcache_b2.5")
    assert row.selector == "zipcache" and row.delta_nll is not None and row.delta_nll.mean == pytest.approx(0.01)
    assert row.niah is not None and row.niah.mean == pytest.approx(2 / 3)
    assert arm_row(tmp_path / "native_int4_per_token_head").bits == pytest.approx(effective_bits(4, 128))
    checks = hypothesis_checks(tmp_path, ["2.5"])
    assert checks["H1 b2.5: zipcache beats uniform"].startswith("yes")
    assert checks["H1 b2.5: zipcache beats window"] == "missing arms"
    assert checks["H0 plugin uniform INT4 vs native int4 (diff CI must include 0)"].startswith("valid")
    md = render_markdown([row], checks)
    assert "kvmix_zipcache_b2.5" in md and "| check | result |" in md
