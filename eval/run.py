"""Evaluation runner: EvalConfig -> JSONL under bench/results/."""

from __future__ import annotations

import json
import time
from pathlib import Path

from pydantic import BaseModel, Field

from eval.datasets.speedbench import synthetic_speedbench
from eval.perf.loadgen import run_closed_loop_sync
from eval.quality.metrics import KlReport, teacher_forced_kl
import torch


class EvalConfig(BaseModel):
    run_id: str
    system: str
    base_url: str
    model_name: str
    dataset: str
    max_examples: int = Field(gt=0)
    concurrency: int = Field(gt=0)
    seed: int
    out_dir: str

    model_config = {"frozen": True}


def run_eval(cfg: EvalConfig) -> Path:
    out = Path(cfg.out_dir) / cfg.run_id
    out.mkdir(parents=True, exist_ok=True)
    prompts = synthetic_speedbench(cfg.max_examples, category="synthetic")
    # quality stub: identical logits => KL 0
    logits = torch.randn(8, 32)
    kl: KlReport = teacher_forced_kl(logits, logits)
    perf = None
    meta = {
        "config": cfg.model_dump(),
        "timestamp": time.time(),
        "kl": kl.model_dump(),
    }
    try:
        perf = run_closed_loop_sync(cfg.base_url, cfg.model_name, prompts, cfg.concurrency)
        meta["perf"] = perf.model_dump()
    except Exception as e:  # noqa: BLE001 — record unreachable endpoint for offline runs
        meta["perf_error"] = str(e)

    path = out / "summary.json"
    path.write_text(json.dumps(meta, indent=2))
    with (out / "prompts.jsonl").open("w") as f:
        for p in prompts:
            f.write(p.model_dump_json() + "\n")
    return path


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--dataset", default="speedbench_syn")
    ap.add_argument("--max-examples", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="bench/results")
    args = ap.parse_args()
    cfg = EvalConfig(
        run_id=args.run_id,
        system=args.system,
        base_url=args.base_url,
        model_name=args.model_name,
        dataset=args.dataset,
        max_examples=args.max_examples,
        concurrency=args.concurrency,
        seed=args.seed,
        out_dir=args.out_dir,
    )
    print(run_eval(cfg))


if __name__ == "__main__":
    main()
