"""Budget curves from aggregate.json: throughput vs budget and quality (KL) vs budget per system."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from eval.aggregate import Row


def read_rows(path: Path) -> list[Row]:
    return [Row.model_validate(r) for r in json.loads(path.read_text())]


def _curves(rows: list[Row], value: str) -> dict[str, list[tuple[int, float]]]:
    out: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for r in rows:
        v = getattr(r, value)
        if v is not None:
            out[r.system].append((r.budget_gb, v))
    return {s: sorted(set(pts)) for s, pts in out.items()}


def plot_budget_curve(rows: list[Row], value: str, ylabel: str, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots()
    for system, pts in sorted(_curves(rows, value).items()):
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=system)
    ax.set_xlabel("GPU memory budget (GB)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aggregate", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    rows = [r for r in read_rows(Path(args.aggregate)) if r.split == args.split and r.concurrency == args.concurrency]
    out = Path(args.out_dir)
    tag = f"{args.split}_c{args.concurrency}"
    plot_budget_curve(rows, "tokens_per_s", "output tokens/s", f"Throughput ({tag})", out / f"throughput_{tag}.png")
    plot_budget_curve(rows, "tpot_p50_ms", "TPOT p50 (ms)", f"TPOT ({tag})", out / f"tpot_{tag}.png")
    plot_budget_curve(rows, "mean_kl", "mean top-K KL vs BF16", "Quality vs budget", out / f"kl_{tag}.png")
    print(out)


if __name__ == "__main__":
    main()
