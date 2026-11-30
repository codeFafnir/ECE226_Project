"""Aggregate mixed-KV arms: bootstrap CIs, realized bits, native perf, paired hypothesis checks, plots."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from statistics import mean

from pydantic import BaseModel

from eval.niah import NiahResult, read_results
from eval.quality.teacher_forced import SequenceQuality
from kvmix.quant import effective_bits

N_LAYERS = 28
HEAD_DIM = 128
N_BOOT = 2000
MIN_SEGMENT_TOKENS = 4096
NATIVE_BITS: dict[str, float] = {
    "auto": 16.0,
    "int8_per_token_head": effective_bits(8, HEAD_DIM),
    "int4_per_token_head": effective_bits(4, HEAD_DIM),
    "turboquant_4bit_nc": 16 / 3.8,
    "turboquant_3bit_nc": 16 / 4.9,
}
SKIP_RE = re.compile(r"^native_int4_skip(\d+)$")


class Interval(BaseModel):
    mean: float
    lo: float
    hi: float

    model_config = {"frozen": True}


class ArmRow(BaseModel):
    arm: str
    selector: str
    bits: float | None
    delta_nll: Interval | None
    kl: Interval | None
    top1: Interval | None
    niah: Interval | None
    tpot_c1_ms: float | None
    tpot_c8_ms: float | None
    tok_s_c8: float | None
    kv_capacity: str | None

    model_config = {"frozen": True}


def bootstrap_ci(values: list[float], seed: int) -> Interval:
    if not values:
        raise ValueError("bootstrap of empty sample")
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(N_BOOT))
    return Interval(mean=mean(values), lo=means[int(0.025 * N_BOOT)], hi=means[int(0.975 * N_BOOT)])


def paired_diff(a: dict[str, float], b: dict[str, float], seed: int) -> Interval:
    """Bootstrap CI of mean(a - b) over documents both arms scored."""
    keys = sorted(a.keys() & b.keys())
    if not keys:
        raise ValueError("no common documents")
    return bootstrap_ci([a[k] - b[k] for k in keys], seed)


def read_quality_rows(arm_dir: Path) -> list[SequenceQuality]:
    path = arm_dir / "quality" / "quality.jsonl"
    if not path.exists():
        return []
    return [SequenceQuality.model_validate_json(l) for l in path.read_text().splitlines() if l.strip()]


def realized_bits(stats_path: Path, hi_bits: int, lo_bits: int) -> float | None:
    """Mean stored bits per element over long requests, from the last layer-0 line of each request."""
    if not stats_path.exists():
        return None
    last: dict[int, dict[str, int]] = {}
    finals: list[dict[str, int]] = []
    for line in stats_path.read_text().splitlines():
        rec = json.loads(line)
        prev = last.get(rec["key"])
        if prev is not None and rec["seq_len"] < prev["seq_len"]:
            finals.append(prev)
        last[rec["key"]] = rec
    finals.extend(last.values())
    long = [r for r in finals if r["seq_len"] >= MIN_SEGMENT_TOKENS]
    if not long:
        return None
    hi_eff, lo_eff = effective_bits(hi_bits, HEAD_DIM), effective_bits(lo_bits, HEAD_DIM)
    return mean((16.0 * r["new"] + hi_eff * r["hi"] + lo_eff * r["lo"]) / (r["new"] + r["hi"] + r["lo"]) for r in long)


def native_bits(arm: str) -> float | None:
    skip = SKIP_RE.match(arm)
    if skip:
        k = int(skip[1])
        return (k * 16.0 + (N_LAYERS - k) * NATIVE_BITS["int4_per_token_head"]) / N_LAYERS
    return NATIVE_BITS.get(arm.removeprefix("native_"))


def _perf(arm_dir: Path, c: int) -> dict[str, float] | None:
    path = arm_dir / "perf" / f"c{c}" / "perf.json"
    return json.loads(path.read_text())["perf"] if path.exists() else None


def arm_row(arm_dir: Path) -> ArmRow:
    arm = arm_dir.name
    quality = read_quality_rows(arm_dir)
    niah: list[NiahResult] = read_results(arm_dir / "niah.jsonl")
    meta_path = arm_dir / "arm.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    bits = (
        realized_bits(arm_dir / "kvstats.jsonl", meta["hi_bits"], meta["lo_bits"])
        if meta else native_bits(arm)
    )
    p1, p8 = _perf(arm_dir, 1), _perf(arm_dir, 8)
    cap = arm_dir / "kv_capacity.txt"
    return ArmRow(
        arm=arm, selector=meta["selector"] if meta else "native", bits=bits,
        delta_nll=bootstrap_ci([q.nll_student - q.nll_ref for q in quality], 0) if quality else None,
        kl=bootstrap_ci([q.mean_kl for q in quality], 1) if quality else None,
        top1=bootstrap_ci([q.top1_agreement for q in quality], 2) if quality else None,
        niah=bootstrap_ci([float(r.correct) for r in niah], 3) if niah else None,
        tpot_c1_ms=p1["tpot_p50_ms"] if p1 else None, tpot_c8_ms=p8["tpot_p50_ms"] if p8 else None,
        tok_s_c8=p8["tokens_per_s"] if p8 else None,
        kv_capacity=cap.read_text().strip().splitlines()[-1] if cap.exists() and cap.read_text().strip() else None,
    )


def _doc_delta(arm_dir: Path) -> dict[str, float]:
    return {q.prompt_id: q.nll_student - q.nll_ref for q in read_quality_rows(arm_dir)}


def _better(root: Path, a: str, b: str) -> str:
    """'yes' if arm a has lower dNLL than b with a paired 95% CI excluding zero."""
    da, db = _doc_delta(root / a), _doc_delta(root / b)
    if not da or not db:
        return "missing arms"
    d = paired_diff(da, db, 4)
    verdict = "yes" if d.hi < 0 else "no (worse)" if d.lo > 0 else "inconclusive"
    return f"{verdict} (dNLL diff {d.mean:+.4f} [{d.lo:+.4f}, {d.hi:+.4f}])"


def _fidelity(root: Path) -> str:
    da, db = _doc_delta(root / "kvmix_uniform4"), _doc_delta(root / "native_int4_per_token_head")
    if not da or not db:
        return "missing arms"
    d = paired_diff(da, db, 5)
    verdict = "valid" if d.lo <= 0 <= d.hi else "INVALID emulation"
    return f"{verdict} (diff {d.mean:+.4f} [{d.lo:+.4f}, {d.hi:+.4f}])"


def hypothesis_checks(root: Path, budgets: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    out["H0 plugin uniform INT4 vs native int4 (diff CI must include 0)"] = _fidelity(root)
    for b in budgets:
        for other in ("uniform", "window"):
            out[f"H1 b{b}: zipcache beats {other}"] = _better(root, f"kvmix_zipcache_b{b}", f"kvmix_{other}_b{b}")
        out[f"H2 b{b}: zipcache beats h2o"] = _better(root, f"kvmix_zipcache_b{b}", f"kvmix_h2o_b{b}")
        out[f"H3 b{b}: zipcache beats keynorm"] = _better(root, f"kvmix_zipcache_b{b}", f"kvmix_keynorm_b{b}")
        out[f"H3 b{b}: keynorm beats random"] = _better(root, f"kvmix_keynorm_b{b}", f"kvmix_random_b{b}")
    return out


def render_markdown(rows: list[ArmRow], checks: dict[str, str]) -> str:
    def f(i: Interval | None, nd: int) -> str:
        return "-" if i is None else f"{i.mean:.{nd}f} [{i.lo:.{nd}f}, {i.hi:.{nd}f}]"

    lines = [
        "| arm | bits | dNLL | KL | top-1 | NIAH | TPOT c1 ms | TPOT c8 ms | tok/s c8 | KV capacity |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r.arm} | {'-' if r.bits is None else f'{r.bits:.2f}'} | {f(r.delta_nll, 4)} | {f(r.kl, 4)} | "
            f"{f(r.top1, 3)} | {f(r.niah, 2)} | {r.tpot_c1_ms or '-'} | {r.tpot_c8_ms or '-'} | "
            f"{r.tok_s_c8 or '-'} | {r.kv_capacity or '-'} |"
        )
    lines += ["", "| check | result |", "|---|---|"] + [f"| {k} | {v} |" for k, v in checks.items()]
    return "\n".join(lines) + "\n"


def plot(rows: list[ArmRow], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    for attr, label in (("delta_nll", "dNLL vs BF16 KV"), ("kl", "top-K KL vs BF16 KV"), ("niah", "NIAH accuracy")):
        fig, ax = plt.subplots()
        for sel in sorted({r.selector for r in rows}):
            pts = sorted(
                (r.bits, getattr(r, attr).mean) for r in rows
                if r.selector == sel and r.bits is not None and getattr(r, attr) is not None
            )
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o" if sel == "native" else ".", label=sel,
                        linestyle="none" if sel == "native" else "-")
        ax.set_xlabel("realized stored bits per KV element")
        ax.set_ylabel(label)
        ax.legend()
        fig.savefig(out_dir / f"{attr}_vs_bits.png", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv-dir", required=True)
    ap.add_argument("--budgets", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    root = Path(args.kv_dir)
    rows = [arm_row(d) for d in sorted(root.iterdir()) if (d / "DONE").exists()]
    checks = hypothesis_checks(root, args.budgets)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"rows": [r.model_dump() for r in rows], "checks": checks}, indent=2))
    (out / "summary.md").write_text(render_markdown(rows, checks))
    plot(rows, out)
    print(f"{out}: {len(rows)} arms")


if __name__ == "__main__":
    main()
