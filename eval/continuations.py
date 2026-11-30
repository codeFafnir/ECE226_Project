"""Greedy continuations from a serving system (FP8 R1); BF16 then scores them locally (eval.reference_bf16)."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import httpx
from pydantic import BaseModel

from eval.datasets.prepare_requests import read_requests
from eval.datasets.schema import EvalRequest
from eval.quality.remote import generate_greedy


class Continuation(BaseModel):
    prompt_id: str
    category: str
    prompt_ids: list[int]
    ref_ids: list[int]

    model_config = {"frozen": True}


def read_continuations(path: Path) -> list[Continuation]:
    if not path.exists():
        return []
    return [Continuation.model_validate_json(l) for l in path.read_text().splitlines() if l.strip()]


async def build_continuations(
    base_url: str, model: str, requests: list[EvalRequest], out: Path, concurrency: int
) -> int:
    done = {c.prompt_id for c in read_continuations(out)}
    todo = [r for r in requests if r.prompt_id not in done]
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient() as client:

        async def one(r: EvalRequest) -> None:
            async with sem:
                ref_ids = await generate_greedy(client, base_url, model, r)
            item = Continuation(
                prompt_id=r.prompt_id, category=r.category, prompt_ids=r.prompt_ids, ref_ids=ref_ids
            )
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
    ap.add_argument("--concurrency", type=int, required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = asyncio.run(
        build_continuations(
            args.base_url, args.model_name, read_requests(Path(args.requests)), out, args.concurrency
        )
    )
    print(f"{out}: built {n} new continuations")


if __name__ == "__main__":
    main()
