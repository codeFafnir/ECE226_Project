"""Gate smoke test: one prompt_logprobs request with real document tokens; prints PASS or raises."""

from __future__ import annotations

import argparse
from pathlib import Path

import httpx

from eval.datasets.prepare_requests import read_requests


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--docs", required=True)
    ap.add_argument("--n-tokens", type=int, required=True)
    args = ap.parse_args()
    ids = read_requests(Path(args.docs))[0].prompt_ids[: args.n_tokens]
    payload = {
        "model": args.model_name, "prompt": ids, "max_tokens": 4, "temperature": 0.0,
        "prompt_logprobs": 5, "return_tokens_as_token_ids": True,
    }
    r = httpx.post(args.base_url.rstrip("/") + "/v1/completions", json=payload, timeout=900.0)
    r.raise_for_status()
    choice = r.json()["choices"][0]
    n = len(choice["prompt_logprobs"])
    if n != len(ids):
        raise ValueError(f"prompt_logprobs has {n} entries for {len(ids)} prompt tokens")
    print(f"PASS prompt_tokens={len(ids)} text={choice['text']!r}")


if __name__ == "__main__":
    main()
