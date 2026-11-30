"""Reference dists for long documents: teacher-force the last N tokens on the BF16-KV server."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import httpx

from eval.datasets.longctx import split_scored
from eval.datasets.prepare_requests import read_requests
from eval.datasets.schema import EvalRequest
from eval.quality.remote import score_continuation
from eval.reference import ReferenceItem, read_reference


async def build_long_reference(
    base_url: str, model: str, requests: list[EvalRequest], out: Path, score_tokens: int, top_k: int
) -> int:
    done = {i.prompt_id for i in read_reference(out)}
    todo = [r for r in requests if r.prompt_id not in done]
    async with httpx.AsyncClient() as client:
        for r in todo:
            s = split_scored(r, score_tokens)
            dists = await score_continuation(client, base_url, model, s.prompt_ids, s.cont_ids, top_k)
            item = ReferenceItem(
                prompt_id=r.prompt_id, category=r.category, prompt_ids=s.prompt_ids,
                ref_ids=s.cont_ids, dists=dists,
            )
            with out.open("a") as f:
                f.write(item.model_dump_json() + "\n")
    return len(todo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--score-tokens", type=int, required=True)
    ap.add_argument("--top-k", type=int, required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = asyncio.run(
        build_long_reference(
            args.base_url, args.model_name, read_requests(Path(args.requests)), out,
            args.score_tokens, args.top_k,
        )
    )
    print(f"{out}: built {n} new reference items")


if __name__ == "__main__":
    main()
