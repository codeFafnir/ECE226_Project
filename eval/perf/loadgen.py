"""Async load generator for OpenAI-compatible endpoints."""

from __future__ import annotations

import asyncio
import time
from statistics import mean, quantiles

import httpx
from pydantic import BaseModel, Field

from eval.datasets.schema import Prompt


class LatencySample(BaseModel):
    prompt_id: str
    ttft_ms: float
    e2e_ms: float
    output_tokens: int

    model_config = {"frozen": True}


class PerfReport(BaseModel):
    n: int
    ttft_p50_ms: float
    ttft_p90_ms: float
    e2e_p50_ms: float
    e2e_p90_ms: float
    tokens_per_s: float

    model_config = {"frozen": True}


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    if len(xs) == 1:
        return xs[0]
    qs = quantiles(xs, n=100, method="inclusive")
    idx = min(99, max(0, int(p) - 1))
    return qs[idx]


async def _one(
    client: httpx.AsyncClient,
    url: str,
    prompt: Prompt,
    model: str,
) -> LatencySample:
    payload = {
        "model": model,
        "prompt": prompt.text,
        "max_tokens": prompt.max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    t0 = time.perf_counter()
    r = await client.post(url, json=payload, timeout=120.0)
    t1 = time.perf_counter()
    r.raise_for_status()
    data = r.json()
    text = data["choices"][0].get("text") or data["choices"][0].get("message", {}).get(
        "content", ""
    )
    # without true streaming, TTFT ≈ E2E for non-stream; mark both
    e2e = (t1 - t0) * 1000.0
    return LatencySample(
        prompt_id=prompt.prompt_id,
        ttft_ms=e2e,
        e2e_ms=e2e,
        output_tokens=max(1, len(text.split())),
    )


async def run_closed_loop(
    base_url: str,
    model: str,
    prompts: list[Prompt],
    concurrency: int,
) -> PerfReport:
    url = base_url.rstrip("/") + "/v1/completions"
    sem = asyncio.Semaphore(concurrency)
    samples: list[LatencySample] = []

    async with httpx.AsyncClient() as client:

        async def wrapped(p: Prompt) -> None:
            async with sem:
                samples.append(await _one(client, url, p, model))

        await asyncio.gather(*(wrapped(p) for p in prompts))

    ttfts = [s.ttft_ms for s in samples]
    e2es = [s.e2e_ms for s in samples]
    total_tokens = sum(s.output_tokens for s in samples)
    total_s = sum(s.e2e_ms for s in samples) / 1000.0
    return PerfReport(
        n=len(samples),
        ttft_p50_ms=_pct(ttfts, 50),
        ttft_p90_ms=_pct(ttfts, 90),
        e2e_p50_ms=_pct(e2es, 50),
        e2e_p90_ms=_pct(e2es, 90),
        tokens_per_s=(total_tokens / total_s) if total_s > 0 else 0.0,
    )


def run_closed_loop_sync(
    base_url: str, model: str, prompts: list[Prompt], concurrency: int
) -> PerfReport:
    return asyncio.run(run_closed_loop(base_url, model, prompts, concurrency))
