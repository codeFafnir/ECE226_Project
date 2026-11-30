"""Long-context eval data: scored documents (8k/16k) and synthetic needle-in-a-haystack prompts."""

from __future__ import annotations

import argparse
import random
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from eval.datasets.prepare_requests import write_requests
from eval.datasets.schema import EvalRequest

Source = Literal["pg19", "wikitext2"]

NEEDLE_TEMPLATE = "The secret passcode is {code}. Remember it."
QUESTION = "\n\nQuestion: What is the secret passcode mentioned in the text above? Answer with the digits only."
SENTINEL = "@@DOC@@"


class NiahItem(BaseModel):
    prompt_id: str
    length: int
    depth: float
    answer: str
    prompt_ids: list[int]

    model_config = {"frozen": True}


class DocSplit(BaseModel):
    prompt_ids: list[int]
    cont_ids: list[int] = Field(min_length=1)


def split_scored(req: EvalRequest, score_tokens: int) -> DocSplit:
    """The last score_tokens tokens are teacher-forced; everything before is the prompt."""
    if score_tokens >= len(req.prompt_ids):
        raise ValueError(f"{req.prompt_id}: score_tokens {score_tokens} >= length {len(req.prompt_ids)}")
    cut = len(req.prompt_ids) - score_tokens
    return DocSplit(prompt_ids=req.prompt_ids[:cut], cont_ids=req.prompt_ids[cut:])


def make_doc_requests(
    streams: list[list[int]], ctx_lens: list[int], n_per_len: int, seed: int, max_tokens: int
) -> list[EvalRequest]:
    """Non-overlapping ctx_len windows drawn across the token streams with a fixed seed."""
    rng = random.Random(seed)
    out: list[EvalRequest] = []
    for ctx in ctx_lens:
        windows = [s[i : i + ctx] for s in streams for i in range(0, len(s) - ctx + 1, ctx)]
        if len(windows) < n_per_len:
            raise ValueError(f"only {len(windows)} windows of {ctx} tokens, need {n_per_len}")
        for j, w in enumerate(rng.sample(windows, n_per_len)):
            out.append(EvalRequest(prompt_id=f"doc{ctx}_{j:02d}", category=f"doc{ctx}", prompt_ids=w, max_tokens=max_tokens))
    return out


def make_niah(
    filler: list[int],
    encode: Callable[[str], list[int]],
    wrap_prefix: list[int],
    wrap_suffix: list[int],
    lengths: list[int],
    depths: list[float],
    seeds: list[int],
) -> list[NiahItem]:
    """Needle at a relative depth inside filler; total prompt length is exactly `length` tokens."""
    question = encode(QUESTION)
    items: list[NiahItem] = []
    for length in lengths:
        for depth in depths:
            for seed in seeds:
                rng = random.Random(seed * 1009 + length)
                code = "".join(str(rng.randrange(10)) for _ in range(5))
                needle = encode(NEEDLE_TEMPLATE.format(code=code))
                room = length - len(wrap_prefix) - len(wrap_suffix) - len(question) - len(needle)
                if room <= 0 or room > len(filler):
                    raise ValueError(f"length {length}: haystack room {room}, filler {len(filler)}")
                start = rng.randrange(0, len(filler) - room + 1)
                hay = filler[start : start + room]
                at = int(depth * room)
                ids = wrap_prefix + hay[:at] + needle + hay[at:] + question + wrap_suffix
                items.append(
                    NiahItem(
                        prompt_id=f"niah{length}_d{int(depth * 100):03d}_s{seed}", length=length,
                        depth=depth, answer=code, prompt_ids=ids,
                    )
                )
    return items


def read_niah(path: Path) -> list[NiahItem]:
    return [NiahItem.model_validate_json(l) for l in path.read_text().splitlines() if l.strip()]


def load_texts(source: Source, n_texts: int) -> list[str]:
    from datasets import load_dataset

    if source == "pg19":
        ds = load_dataset("emozilla/pg19-test", split="test", streaming=True)
        return [row["text"] for row, _ in zip(ds, range(n_texts))]
    rows = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")["text"]
    return ["".join(rows)]


def main() -> None:
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--source", choices=["pg19", "wikitext2"], required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ctx-lens", type=int, nargs="+", required=True)
    ap.add_argument("--n-per-len", type=int, required=True)
    ap.add_argument("--depths", type=float, nargs="+", required=True)
    ap.add_argument("--niah-seeds", type=int, nargs="+", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--perf-max-tokens", type=int, required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    def encode(text: str) -> list[int]:
        return list(tok(text, add_special_tokens=False)["input_ids"])

    streams = [encode(t) for t in load_texts(args.source, args.n_per_len * 3)]
    out = Path(args.out_dir)
    docs = make_doc_requests(streams, args.ctx_lens, args.n_per_len, args.seed, 1)
    write_requests(out / "docs.jsonl", docs)
    perf = make_doc_requests(streams, args.ctx_lens, args.n_per_len, args.seed, args.perf_max_tokens)
    write_requests(out / "perf.jsonl", perf)
    templated = tok.apply_chat_template(
        [{"role": "user", "content": SENTINEL}], add_generation_prompt=True, tokenize=False
    )
    pre, post = templated.split(SENTINEL)
    niah = make_niah(
        max(streams, key=len), encode, encode(pre), encode(post), args.ctx_lens, args.depths, args.niah_seeds
    )
    (out / "niah.jsonl").write_text("".join(i.model_dump_json() + "\n" for i in niah))
    print(f"{out}: {len(docs)} docs, {len(niah)} niah prompts")


if __name__ == "__main__":
    main()
