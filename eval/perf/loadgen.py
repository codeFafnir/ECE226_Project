"""Async streaming load generator for OpenAI-compatible /v1/completions (vLLM)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from pathlib import Path
from statistics import quantiles

import httpx
from pydantic import BaseModel

from eval.datasets.schema import EvalRequest


class RequestRecord(BaseModel):
    prompt_id: str
    category: str
    ok: bool
    error: str | None
    t_start_s: float
    ttft_s: float | None
    e2e_s: float
    prompt_tokens: int
    output_tokens: int

    model_config = {"frozen": True}


class PerfReport(BaseModel):
    n_ok: int
    n_failed: int
    wall_s: float
    ttft_p50_ms: float
    ttft_p90_ms: float
    tpot_p50_ms: float
    e2e_p50_ms: float
    e2e_p90_ms: float
    output_tokens: int
    tokens_per_s: float

    model_config = {"frozen": True}


class StreamEvent(BaseModel):
    text: str
    completion_tokens: int | None
    done: bool

    model_config = {"frozen": True}


def parse_sse_line(line: str) -> StreamEvent | None:
    """Parse one SSE line; None for blank/comment lines."""
    if not line.startswith("data:"):
        return None
    body = line[len("data:") :].strip()
    if body == "[DONE]":
        return StreamEvent(text="", completion_tokens=None, done=True)
    data = json.loads(body)
    choices = data.get("choices") or []
    text = str(choices[0].get("text") or "") if choices else ""
    usage = data.get("usage")
    tokens = int(usage["completion_tokens"]) if usage else None
    return StreamEvent(text=text, completion_tokens=tokens, done=False)


def percentile(xs: list[float], p: int) -> float:
    if not xs:
        raise ValueError("percentile of empty list")
    if len(xs) == 1:
        return xs[0]
    return quantiles(xs, n=100, method="inclusive")[p - 1]


def summarize(records: list[RequestRecord], wall_s: float) -> PerfReport:
    ok = [r for r in records if r.ok and r.ttft_s is not None]
    if not ok:
        raise ValueError(f"no successful requests among {len(records)}")
    ttfts = [float(r.ttft_s) * 1000.0 for r in ok if r.ttft_s is not None]
    e2es = [r.e2e_s * 1000.0 for r in ok]
    tpots = [
        (r.e2e_s - float(r.ttft_s)) * 1000.0 / (r.output_tokens - 1)
        for r in ok
        if r.ttft_s is not None and r.output_tokens > 1
    ]
    total_tokens = sum(r.output_tokens for r in ok)
    return PerfReport(
        n_ok=len(ok),
        n_failed=len(records) - len(ok),
        wall_s=wall_s,
        ttft_p50_ms=percentile(ttfts, 50),
        ttft_p90_ms=percentile(ttfts, 90),
        tpot_p50_ms=percentile(tpots, 50) if tpots else 0.0,
        e2e_p50_ms=percentile(e2es, 50),
        e2e_p90_ms=percentile(e2es, 90),
        output_tokens=total_tokens,
        tokens_per_s=total_tokens / wall_s,
    )


async def _one(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    req: EvalRequest,
    t0_run: float,
) -> RequestRecord:
    payload = {
        "model": model,
        "prompt": req.prompt_ids,
        "max_tokens": req.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t_start = time.perf_counter()
    ttft: float | None = None
    tokens = 0
    try:
        async with client.stream("POST", url, json=payload, timeout=1800.0) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                ev = parse_sse_line(line)
                if ev is None or ev.done:
                    continue
                if ev.text and ttft is None:
                    ttft = time.perf_counter() - t_start
                if ev.completion_tokens is not None:
                    tokens = ev.completion_tokens
    except httpx.HTTPError as e:
        return RequestRecord(
            prompt_id=req.prompt_id, category=req.category, ok=False, error=repr(e),
            t_start_s=t_start - t0_run, ttft_s=None, e2e_s=time.perf_counter() - t_start,
            prompt_tokens=len(req.prompt_ids), output_tokens=0,
        )
    return RequestRecord(
        prompt_id=req.prompt_id, category=req.category, ok=ttft is not None, error=None if ttft is not None else "no tokens streamed",
        t_start_s=t_start - t0_run, ttft_s=ttft, e2e_s=time.perf_counter() - t_start,
        prompt_tokens=len(req.prompt_ids), output_tokens=tokens,
    )


async def run_closed_loop(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    requests: list[EvalRequest],
    concurrency: int,
    sink: Callable[[RequestRecord], None],
) -> tuple[list[RequestRecord], float]:
    """Closed loop with `concurrency` in flight. Returns (records, wall seconds)."""
    url = base_url.rstrip("/") + "/v1/completions"
    sem = asyncio.Semaphore(concurrency)
    records: list[RequestRecord] = []
    t0 = time.perf_counter()

    async def wrapped(r: EvalRequest) -> None:
        async with sem:
            rec = await _one(client, url, model, r, t0)
        records.append(rec)
        sink(rec)

    await asyncio.gather(*(wrapped(r) for r in requests))
    return records, time.perf_counter() - t0


def read_done_ids(path: Path) -> set[str]:
    """Prompt ids already completed OK in a records JSONL (for resume)."""
    if not path.exists():
        return set()
    done: set[str] = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = RequestRecord.model_validate_json(line)
        if rec.ok:
            done.add(rec.prompt_id)
    return done


def jsonl_sink(path: Path) -> Callable[[RequestRecord], None]:
    def write(rec: RequestRecord) -> None:
        with path.open("a") as f:
            f.write(rec.model_dump_json() + "\n")

    return write
