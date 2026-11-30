"""HTTP calls to a vLLM server for greedy reference generation and teacher-forced scoring."""

from __future__ import annotations

import httpx

from eval.datasets.schema import EvalRequest
from eval.quality.teacher_forced import PositionDist, parse_prompt_logprobs


def parse_generated_token_ids(tokens: list[str]) -> list[int]:
    """vLLM `return_tokens_as_token_ids` yields strings like 'token_id:123'."""
    prefix = "token_id:"
    out: list[int] = []
    for t in tokens:
        if not t.startswith(prefix):
            raise ValueError(f"unexpected token string {t!r}; need return_tokens_as_token_ids")
        out.append(int(t[len(prefix) :]))
    return out


async def generate_greedy(
    client: httpx.AsyncClient, base_url: str, model: str, req: EvalRequest
) -> list[int]:
    payload = {
        "model": model,
        "prompt": req.prompt_ids,
        "max_tokens": req.max_tokens,
        "temperature": 0.0,
        "logprobs": 1,
        "return_tokens_as_token_ids": True,
    }
    r = await client.post(base_url.rstrip("/") + "/v1/completions", json=payload, timeout=1800.0)
    r.raise_for_status()
    tokens = r.json()["choices"][0]["logprobs"]["tokens"]
    return parse_generated_token_ids(tokens)


async def score_continuation(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt_ids: list[int],
    cont_ids: list[int],
    top_k: int,
) -> list[PositionDist]:
    """Teacher-force cont_ids after prompt_ids; return one PositionDist per continuation token."""
    seq = prompt_ids + cont_ids
    payload = {
        "model": model,
        "prompt": seq,
        "max_tokens": 1,
        "temperature": 0.0,
        "prompt_logprobs": top_k,
        "return_tokens_as_token_ids": True,
    }
    r = await client.post(base_url.rstrip("/") + "/v1/completions", json=payload, timeout=1800.0)
    r.raise_for_status()
    raw = r.json()["choices"][0]["prompt_logprobs"]
    return parse_prompt_logprobs(raw, seq, len(prompt_ids))
