"""Needle-in-a-haystack: greedy generation on a vLLM server, exact-match scoring (resumable)."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import httpx
from pydantic import BaseModel

from eval.datasets.longctx import NiahItem, read_niah

MAX_NEW_TOKENS = 24


class NiahResult(BaseModel):
    prompt_id: str
    length: int
    depth: float
    answer: str
    output: str
    correct: bool

    model_config = {"frozen": True}


def read_results(path: Path) -> list[NiahResult]:
    if not path.exists():
        return []
    return [NiahResult.model_validate_json(l) for l in path.read_text().splitlines() if l.strip()]


def is_correct(output: str, answer: str) -> bool:
    return answer in "".join(ch for ch in output if ch.isdigit())


async def generate_text(client: httpx.AsyncClient, base_url: str, model: str, item: NiahItem) -> str:
    payload = {
        "model": model, "prompt": item.prompt_ids, "max_tokens": MAX_NEW_TOKENS, "temperature": 0.0,
    }
    r = await client.post(base_url.rstrip("/") + "/v1/completions", json=payload, timeout=1800.0)
    r.raise_for_status()
    return str(r.json()["choices"][0]["text"])


async def run_niah(base_url: str, model: str, items: list[NiahItem], out: Path) -> int:
    done = {r.prompt_id for r in read_results(out)}
    todo = [i for i in items if i.prompt_id not in done]
    async with httpx.AsyncClient() as client:
        for item in todo:
            text = await generate_text(client, base_url, model, item)
            res = NiahResult(
                prompt_id=item.prompt_id, length=item.length, depth=item.depth, answer=item.answer,
                output=text, correct=is_correct(text, item.answer),
            )
            with out.open("a") as f:
                f.write(res.model_dump_json() + "\n")
    return len(todo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--niah", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = asyncio.run(run_niah(args.base_url, args.model_name, read_niah(Path(args.niah)), out))
    res = read_results(out)
    print(f"{out}: ran {n}, accuracy {sum(r.correct for r in res)}/{len(res)}")


if __name__ == "__main__":
    main()
