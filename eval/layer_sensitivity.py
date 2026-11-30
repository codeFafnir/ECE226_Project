"""Per-layer KV sensitivity: quantize one layer at a time via the plugin's control file, rank by dNLL."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import httpx

from eval.quality.remote import score_continuation
from eval.quality.teacher_forced import compare_sequences, summarize_quality
from eval.reference import ReferenceItem, read_reference


def most_sensitive(delta_nll: dict[int, float], k: int) -> list[int]:
    """Layer indices with the largest dNLL, ascending by index."""
    return sorted(sorted(delta_nll, key=lambda layer: delta_nll[layer], reverse=True)[:k])


async def sweep_layers(
    base_url: str, model: str, refs: list[ReferenceItem], control: Path, n_layers: int, top_k: int
) -> dict[int, float]:
    out: dict[int, float] = {}
    async with httpx.AsyncClient() as client:
        for layer in range(n_layers):
            control.write_text(str(layer))
            qs = []
            for r in refs:
                student = await score_continuation(client, base_url, model, r.prompt_ids, r.ref_ids, top_k)
                qs.append(compare_sequences(r.prompt_id, r.category, r.dists, student))
            out[layer] = summarize_quality(qs).mean_delta_nll
    control.write_text("-1")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--n-docs", type=int, required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--n-layers", type=int, required=True)
    ap.add_argument("--keep", type=int, required=True)
    ap.add_argument("--top-k", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    refs = read_reference(Path(args.reference))[: args.n_docs]
    delta = asyncio.run(
        sweep_layers(args.base_url, args.model_name, refs, Path(args.control), args.n_layers, args.top_k)
    )
    keep = most_sensitive(delta, args.keep)
    Path(args.out).write_text(json.dumps({"delta_nll": delta, "keep_layers": keep}, indent=2))
    print(",".join(str(i) for i in keep))


if __name__ == "__main__":
    main()
