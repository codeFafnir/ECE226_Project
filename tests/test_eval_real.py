"""P2: real eval harness against a fake vLLM (httpx.MockTransport)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from eval.datasets.schema import EvalRequest
from eval.datasets.speedbench import MASK_MARKER, row_to_prompt, subsample_stratified
from eval.perf.loadgen import (
    jsonl_sink,
    parse_sse_line,
    read_done_ids,
    run_closed_loop,
    summarize,
)
from eval.quality.remote import generate_greedy, score_continuation
from eval.quality.teacher_forced import compare_sequences, summarize_quality, topk_kl

N_OUT = 5
DELAY_S = 0.02


class _SlowStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks

    async def __aiter__(self):  # type: ignore[no-untyped-def]
        for c in self.chunks:
            await asyncio.sleep(DELAY_S)
            yield c


def _sse(obj: dict[str, object]) -> bytes:
    return f"data: {json.dumps(obj)}\n\n".encode()


def _stream_response() -> httpx.Response:
    chunks = [_sse({"choices": [{"text": f"t{i}"}]}) for i in range(N_OUT)]
    chunks.append(_sse({"choices": [], "usage": {"completion_tokens": N_OUT}}))
    chunks.append(b"data: [DONE]\n\n")
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_SlowStream(chunks))


def _reqs(n: int) -> list[EvalRequest]:
    return [EvalRequest(prompt_id=f"p{i}", category="coding", prompt_ids=[1, 2, 3], max_tokens=8) for i in range(n)]


def test_parse_sse() -> None:
    ev = parse_sse_line('data: {"choices":[{"text":"hi"}]}')
    assert ev is not None and ev.text == "hi" and not ev.done
    assert parse_sse_line("data: [DONE]").done  # type: ignore[union-attr]
    assert parse_sse_line(": keepalive") is None


def test_loadgen_ttft_tpot_and_wallclock_throughput(tmp_path: Path) -> None:
    async def go() -> tuple[list, float]:
        transport = httpx.MockTransport(lambda req: _stream_response())
        async with httpx.AsyncClient(transport=transport) as c:
            return await run_closed_loop(
                c, "http://x", "m", _reqs(8), 4, jsonl_sink(tmp_path / "r.jsonl")
            )

    records, wall = asyncio.run(go())
    assert all(r.ok and r.output_tokens == N_OUT for r in records)
    assert all(r.ttft_s is not None and r.ttft_s < r.e2e_s for r in records)
    rep = summarize(records, wall)
    # concurrency 4 => wall clearly below the sum of latencies (old code used the sum)
    assert wall < 0.6 * sum(r.e2e_s for r in records)
    assert rep.tokens_per_s == pytest.approx(8 * N_OUT / wall)
    assert rep.tpot_p50_ms == pytest.approx(DELAY_S * 1000.0, rel=0.8)
    assert read_done_ids(tmp_path / "r.jsonl") == {f"p{i}" for i in range(8)}


def test_loadgen_failure_recorded_not_raised() -> None:
    async def go() -> list:
        transport = httpx.MockTransport(lambda req: httpx.Response(500, text="boom"))
        async with httpx.AsyncClient(transport=transport) as c:
            recs, _ = await run_closed_loop(c, "http://x", "m", _reqs(2), 1, lambda r: None)
            return recs

    recs = asyncio.run(go())
    assert all(not r.ok and r.error for r in recs)


def test_masked_rows_rejected_and_stratified_subsample() -> None:
    row = {"question_id": "q", "category": "coding", "turns": [f"x {MASK_MARKER} y"]}
    with pytest.raises(ValueError, match="masked"):
        row_to_prompt(row, "qualitative")
    with pytest.raises(ValueError, match="missing columns"):
        row_to_prompt({"question_id": "q"}, "qualitative")
    ps = [
        row_to_prompt({"question_id": f"{c}{i}", "category": c, "turns": ["a", "b"]}, "qualitative")
        for c in ("coding", "math", "qa")
        for i in range(10)
    ]
    sub = subsample_stratified(ps, 6, seed=0)
    assert len(sub) == 6 and {p.category for p in sub} == {"coding", "math", "qa"}
    assert sub == subsample_stratified(ps, 6, seed=0)
    assert ps[0].text == "a" and ps[0].multiturn


def _fake_lm(student_rank2_every: int) -> httpx.MockTransport:
    """prompt_logprobs: actual token rank 1 (lp -0.1) unless every k-th position (student)."""

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        prompt = body["prompt"]
        if "prompt_logprobs" in body:
            raw: list[dict | None] = [None]
            for i in range(1, len(prompt)):
                t = prompt[i]
                bad = student_rank2_every > 0 and i % student_rank2_every == 0
                d = {
                    str(t): {"logprob": -1.6 if bad else -0.1, "rank": 2 if bad else 1, "decoded_token": "x"},
                    str(t + 1): {"logprob": -0.3 if bad else -2.5, "rank": 1 if bad else 2, "decoded_token": "y"},
                    str(t + 2): {"logprob": -3.0, "rank": 3, "decoded_token": "z"},
                }
                raw.append(d)
            return httpx.Response(200, json={"choices": [{"prompt_logprobs": raw, "text": ""}]})
        toks = [f"token_id:{10 + i}" for i in range(body["max_tokens"])]
        return httpx.Response(200, json={"choices": [{"logprobs": {"tokens": toks}}]})

    return httpx.MockTransport(handler)


def test_teacher_forced_pipeline_ref_vs_ref_and_degraded() -> None:
    async def go() -> tuple[list, list, list]:
        async with httpx.AsyncClient(transport=_fake_lm(0)) as c_ref, httpx.AsyncClient(
            transport=_fake_lm(3)
        ) as c_stu:
            req = _reqs(1)[0]
            ids = await generate_greedy(c_ref, "http://r", "m", req)
            ref = await score_continuation(c_ref, "http://r", "m", req.prompt_ids, ids, 3)
            same = await score_continuation(c_ref, "http://r", "m", req.prompt_ids, ids, 3)
            stu = await score_continuation(c_stu, "http://s", "m", req.prompt_ids, ids, 3)
            return ref, same, stu

    ref, same, stu = asyncio.run(go())
    ident = compare_sequences("p", "coding", ref, same)
    assert ident.mean_kl == pytest.approx(0.0, abs=1e-9)
    assert ident.top1_agreement == 1.0
    bad = compare_sequences("p", "coding", ref, stu)
    assert bad.mean_kl > 0.05
    assert bad.top1_agreement < 1.0
    assert bad.nll_student > bad.nll_ref
    s = summarize_quality([ident, bad])
    assert s.n_sequences == 2 and s.mean_delta_nll > 0


def test_topk_kl_missing_token_is_penalized() -> None:
    from eval.quality.teacher_forced import PositionDist

    ref = PositionDist(token_id=1, logprob=-0.1, rank=1, topk={1: -0.1, 2: -2.4})
    stu_missing = PositionDist(token_id=1, logprob=-0.1, rank=1, topk={1: -0.1, 9: -2.0})
    stu_same = PositionDist(token_id=1, logprob=-0.1, rank=1, topk={1: -0.1, 2: -2.4})
    assert topk_kl(ref, stu_same) == pytest.approx(0.0, abs=1e-9)
    assert topk_kl(ref, stu_missing) > 0.0
