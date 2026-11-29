"""Plot Pareto / bars from aggregate.json (matplotlib)."""

from __future__ import annotations

import json
from pathlib import Path


def plot_kl_bars(aggregate_path: Path, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    rows = json.loads(aggregate_path.read_text())
    labels = [r["run_id"] for r in rows]
    vals = [r["mean_kl"] if r["mean_kl"] is not None else 0.0 for r in rows]
    fig, ax = plt.subplots()
    ax.bar(labels, vals)
    ax.set_ylabel("mean KL")
    ax.set_title("Quality vs standalone (KL)")
    fig.autofmt_xdate(rotation=45)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--aggregate", default="bench/results/aggregate.json")
    ap.add_argument("--out", default="bench/results/kl_bars.png")
    args = ap.parse_args()
    plot_kl_bars(Path(args.aggregate), Path(args.out))
    print(args.out)


if __name__ == "__main__":
    main()
