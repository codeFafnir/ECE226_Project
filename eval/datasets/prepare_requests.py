"""Tokenize prepared SPEED-Bench prompts once; every system receives the same token ids."""

from __future__ import annotations

import argparse
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from eval.datasets.schema import EvalRequest, Prompt
from eval.datasets.speedbench import load_speedbench_prepared


def build_prompt_ids(tokenizer: PreTrainedTokenizerBase, text: str) -> list[int]:
    """Chat template, tokenized client-side so every system sees the same ids.

    Thinking is disabled only when the template declares ``enable_thinking``.
    """
    template = tokenizer.chat_template or ""
    thinking = {"enable_thinking": False} if "enable_thinking" in template else {}
    templated = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        add_generation_prompt=True,
        tokenize=False,
        **thinking,
    )
    return list(tokenizer(templated, add_special_tokens=False)["input_ids"])


def to_request(tokenizer: PreTrainedTokenizerBase, p: Prompt) -> EvalRequest:
    return EvalRequest(
        prompt_id=p.prompt_id,
        category=p.category,
        prompt_ids=build_prompt_ids(tokenizer, p.text),
        max_tokens=p.max_tokens,
    )


def write_requests(path: Path, requests: list[EvalRequest]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r.model_dump_json() + "\n" for r in requests))


def read_requests(path: Path) -> list[EvalRequest]:
    return [EvalRequest.model_validate_json(l) for l in path.read_text().splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="prepare_data.py output dir")
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-examples", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tokenizer", required=True, help="HF model id or local path")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    prompts = load_speedbench_prepared(Path(args.data_dir), args.config, args.max_examples, args.seed)
    reqs = [to_request(tok, p) for p in prompts]
    write_requests(Path(args.out), reqs)
    lens = sorted(len(r.prompt_ids) for r in reqs)
    print(f"{args.out}: n={len(reqs)} prompt_tokens min={lens[0]} median={lens[len(lens)//2]} max={lens[-1]}")


if __name__ == "__main__":
    main()
