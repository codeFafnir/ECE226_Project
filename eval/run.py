"""Perf run: stream requests at a vLLM-compatible server; resumable per-request JSONL."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx
from pydantic import BaseModel, Field

from eval.datasets.prepare_requests import read_requests
from eval.perf.loadgen import jsonl_sink, read_done_ids, run_closed_loop, summarize


class EvalConfig(BaseModel):
    run_id: str
    system: str
    base_url: str
    model_name: str
    requests_path: str
    concurrency: int = Field(gt=0)
    out_dir: str

    model_config = {"frozen": True}


async def run_eval(cfg: EvalConfig) -> Path:
    out = Path(cfg.out_dir) / cfg.run_id
    out.mkdir(parents=True, exist_ok=True)
    records_path = out / "requests.jsonl"
    done = read_done_ids(records_path)
    todo = [r for r in read_requests(Path(cfg.requests_path)) if r.prompt_id not in done]
    sink = jsonl_sink(records_path)
    async with httpx.AsyncClient() as client:
        new_records, wall_s = await run_closed_loop(
            client, cfg.base_url, cfg.model_name, todo, cfg.concurrency, sink
        )
    # throughput uses this invocation only; resumed records keep their own timings in requests.jsonl
    report = summarize(new_records, wall_s)
    summary = out / "perf.json"
    summary.write_text(
        json.dumps(
            {
                "config": cfg.model_dump(),
                "timestamp": time.time(),
                "resumed_from": len(done),
                "perf": report.model_dump(),
            },
            indent=2,
        )
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    cfg = EvalConfig(
        run_id=args.run_id, system=args.system, base_url=args.base_url,
        model_name=args.model_name, requests_path=args.requests,
        concurrency=args.concurrency, out_dir=args.out_dir,
    )
    print(asyncio.run(run_eval(cfg)))


if __name__ == "__main__":
    main()
