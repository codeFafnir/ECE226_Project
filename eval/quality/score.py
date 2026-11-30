"""Score a system against the BF16 reference by teacher-forcing reference tokens."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import httpx

from eval.quality.remote import score_continuation
from eval.quality.teacher_forced import (
    QualitySummary,
    SequenceQuality,
    compare_sequences,
    summarize_quality,
)
from eval.reference import ReferenceItem, read_reference


def read_quality(path: Path) -> list[SequenceQuality]:
    if not path.exists():
        return []
    return [SequenceQuality.model_validate_json(l) for l in path.read_text().splitlines() if l.strip()]


def summarize_by_category(items: list[SequenceQuality]) -> dict[str, QualitySummary]:
    cats = sorted({i.category for i in items})
    return {c: summarize_quality([i for i in items if i.category == c]) for c in cats}


async def score_system(
    base_url: str, model: str, refs: list[ReferenceItem], out: Path, top_k: int, concurrency: int
) -> int:
    done = {q.prompt_id for q in read_quality(out)}
    todo = [r for r in refs if r.prompt_id not in done]
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient() as client:

        async def one(r: ReferenceItem) -> None:
            async with sem:
                student = await score_continuation(
                    client, base_url, model, r.prompt_ids, r.ref_ids, top_k
                )
            q = compare_sequences(r.prompt_id, r.category, r.dists, student)
            with out.open("a") as f:
                f.write(q.model_dump_json() + "\n")

        await asyncio.gather(*(one(r) for r in todo))
    return len(todo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--top-k", type=int, required=True)
    ap.add_argument("--concurrency", type=int, required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_path = out_dir / "quality.jsonl"
    n = asyncio.run(
        score_system(
            args.base_url, args.model_name, read_reference(Path(args.reference)),
            seq_path, args.top_k, args.concurrency,
        )
    )
    items = read_quality(seq_path)
    (out_dir / "quality.json").write_text(
        json.dumps(
            {
                "overall": summarize_quality(items).model_dump(),
                "by_category": {c: s.model_dump() for c, s in summarize_by_category(items).items()},
            },
            indent=2,
        )
    )
    print(f"{out_dir}: scored {n} new sequences, {len(items)} total")


if __name__ == "__main__":
    main()
