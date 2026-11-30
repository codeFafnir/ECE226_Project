"""Build greedy reference continuations + top-K dists from the BF16 reference server (R2)."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import httpx
from pydantic import BaseModel

from eval.datasets.prepare_requests import read_requests
from eval.datasets.schema import EvalRequest
from eval.quality.remote import generate_greedy, score_continuation
from eval.quality.teacher_forced import PositionDist


class ReferenceItem(BaseModel):
    prompt_id: str
    category: str
    prompt_ids: list[int]
    ref_ids: list[int]
    dists: list[PositionDist]

    model_config = {"frozen": True}


def read_reference(path: Path) -> list[ReferenceItem]:
    if not path.exists():
        return []
    return [ReferenceItem.model_validate_json(l) for l in path.read_text().splitlines() if l.strip()]


async def _build_one(
    client: httpx.AsyncClient, base_url: str, model: str, req: EvalRequest, top_k: int
) -> ReferenceItem:
    ref_ids = await generate_greedy(client, base_url, model, req)
    dists = await score_continuation(client, base_url, model, req.prompt_ids, ref_ids, top_k)
    return ReferenceItem(
        prompt_id=req.prompt_id, category=req.category, prompt_ids=req.prompt_ids,
        ref_ids=ref_ids, dists=dists,
    )


async def build_reference(
    base_url: str, model: str, requests: list[EvalRequest], out: Path, top_k: int, concurrency: int
) -> int:
    done = {i.prompt_id for i in read_reference(out)}
    todo = [r for r in requests if r.prompt_id not in done]
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient() as client:

        async def one(r: EvalRequest) -> None:
            async with sem:
                item = await _build_one(client, base_url, model, r, top_k)
            with out.open("a") as f:
                f.write(item.model_dump_json() + "\n")

        await asyncio.gather(*(one(r) for r in todo))
    return len(todo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-k", type=int, required=True)
    ap.add_argument("--concurrency", type=int, required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = asyncio.run(
        build_reference(
            args.base_url, args.model_name, read_requests(Path(args.requests)), out,
            args.top_k, args.concurrency,
        )
    )
    print(f"{out}: built {n} new reference items")


if __name__ == "__main__":
    main()
