"""Calibration & evaluation benchmarks (GPQA-Main/Diamond, RULER 4K-16K, AIME25)."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any

from datasets import load_dataset


@dataclass
class GPQAItem:
    idx: int
    prompt: str
    gold_letter: str
    question: str


def _normalize_q(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def load_gpqa_splits(seed: int = 42) -> tuple[list[GPQAItem], list[GPQAItem]]:
    """Load disjoint GPQA-Main (calibration) and GPQA-Diamond (evaluation) splits."""
    rng = random.Random(seed)
    main_ds = load_dataset("Wanfq/gpqa", "gpqa_main", split="train")
    diam_ds = load_dataset("Wanfq/gpqa", "gpqa_diamond", split="train")

    diam_questions = {_normalize_q(row["Question"]) for row in diam_ds}

    def format_rows(ds: Any, exclude: set[str] | None = None) -> list[GPQAItem]:
        items: list[GPQAItem] = []
        letters = ["A", "B", "C", "D"]
        for i, row in enumerate(ds):
            q = row["Question"].strip()
            if exclude is not None and _normalize_q(q) in exclude:
                continue
            choices = [
                (row["Correct Answer"].strip(), True),
                (row["Incorrect Answer 1"].strip(), False),
                (row["Incorrect Answer 2"].strip(), False),
                (row["Incorrect Answer 3"].strip(), False),
            ]
            rng.shuffle(choices)
            gold = letters[[c[1] for c in choices].index(True)]
            opts = "\n".join(f"{letters[j]}. {choices[j][0]}" for j in range(4))
            prompt = (
                "Answer the following multiple-choice graduate-level science question. "
                "Reason concisely step by step (keep your derivation brief), then put your final choice letter inside \\boxed{}.\n\n"
                f"Question:\n{q}\n\nChoices:\n{opts}"
            )
            items.append(GPQAItem(idx=i, prompt=prompt, gold_letter=gold, question=q))
        return items

    cal_items = format_rows(main_ds, exclude=diam_questions)
    eval_items = format_rows(diam_ds, exclude=None)
    return cal_items, eval_items


def extract_mc_answer(text: str) -> str | None:
    """Extract multiple-choice letter (A-D) from model output."""
    boxed = re.findall(r"\\boxed\{([A-Da-d])\}", text)
    if boxed:
        return boxed[-1].upper()
    patterns = [
        r"(?:final answer|correct answer|answer)\s*(?:is|:)\s*\(?([A-Da-d])\)?",
        r"\*\*([A-Da-d])\*\*",
        r"(?:^|\n)\s*([A-Da-d])[\.\)]\s*$",
    ]
    for pat in patterns:
        m = re.findall(pat, text, flags=re.IGNORECASE | re.MULTILINE)
        if m:
            return m[-1].upper()
    return None


@dataclass
class RULERItem:
    task: str
    target_len: int
    prompt: str
    answers: list[str]


def _load_haystack_sentences() -> list[str]:
    """Load natural English paragraphs from wikitext-2-raw-v1 as haystack filler."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    paras = [row["text"].strip() for row in ds if len(row["text"].strip()) > 120 and not row["text"].strip().startswith("=")]
    if len(paras) < 200:
        ds_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
        paras.extend(
            row["text"].strip() for row in ds_val if len(row["text"].strip()) > 120 and not row["text"].strip().startswith("=")
        )
    return paras


def build_ruler_dataset(
    tokenizer: Any,
    lengths: tuple[int, ...] = (4096, 8192, 16384),
    samples_per_task: int = 10,
    seed: int = 42,
) -> list[RULERItem]:
    """Build RULER-style long-context MK-NIAH, MV-NIAH, and Variable Tracking items."""
    rng = random.Random(seed)
    paras = _load_haystack_sentences()
    items: list[RULERItem] = []

    def make_filler(approx_tokens: int) -> list[str]:
        chunks = []
        tok_est = 0
        while tok_est < approx_tokens:
            p = rng.choice(paras)
            chunks.append(p)
            tok_est += max(1, len(p) // 4)
        return chunks

    def insert_needles(chunks: list[str], needles: list[str]) -> str:
        out = list(chunks)
        positions = sorted(rng.sample(range(1, max(2, len(out))), k=min(len(needles), max(1, len(out) - 1))))
        for offset, (pos, needle) in enumerate(zip(positions, needles)):
            out.insert(pos + offset, needle)
        return "\n\n".join(out)

    def fit_to_length(needles: list[str], question: str, target_len: int) -> str:
        # Reserve ~120 tokens for chat wrapper + question + generation prompt
        budget = target_len - 120
        chunks = make_filler(budget)
        doc = insert_needles(chunks, needles)
        prompt = f"{doc}\n\n{question}"
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        while len(ids) > target_len - 64 and len(chunks) > len(needles) + 2:
            drop = max(1, (len(ids) - (target_len - 96)) // 80)
            # Drop filler chunks without touching needles by rebuilding fewer chunks
            chunks = chunks[: max(len(needles) + 2, len(chunks) - drop)]
            doc = insert_needles(chunks, needles)
            prompt = f"{doc}\n\n{question}"
            ids = tokenizer.encode(prompt, add_special_tokens=False)
        while len(ids) < target_len - 180:
            chunks.extend(make_filler((target_len - 120 - len(ids))))
            doc = insert_needles(chunks, needles)
            prompt = f"{doc}\n\n{question}"
            ids = tokenizer.encode(prompt, add_special_tokens=False)
        return prompt

    words = ["amber", "cobalt", "quartz", "falcon", "cedar", "prism", "granite", "velvet", "copper", "orchid", "zenith", "harbor"]

    for target_len in lengths:
        # 1. Multi-Key NIAH (4 needles, retrieve 1 target key's 6-digit value)
        for _ in range(samples_per_task):
            keys = [f"{rng.choice(words)}-{rng.randint(100, 999)}" for _ in range(4)]
            vals = [str(rng.randint(100000, 999999)) for _ in range(4)]
            needles = [f"NOTE: The special magic number for {k} is: {v}." for k, v in zip(keys, vals)]
            t_idx = rng.randrange(4)
            q = f"What is the special magic number for {keys[t_idx]} mentioned in the text above? Reply with only the number."
            items.append(RULERItem(task="mk_niah", target_len=target_len, prompt=fit_to_length(needles, q, target_len), answers=[vals[t_idx]]))

        # 2. Multi-Value NIAH (4 values for same key + distractors)
        for _ in range(samples_per_task):
            target_key = f"{rng.choice(words)}-{rng.randint(100, 999)}"
            other_key = f"{rng.choice(words)}-{rng.randint(100, 999)}"
            t_vals = [str(rng.randint(10000, 99999)) for _ in range(4)]
            d_vals = [str(rng.randint(10000, 99999)) for _ in range(2)]
            needles = [f"RECORD: One valid magic number for {target_key} is {v}." for v in t_vals] + [
                f"RECORD: One valid magic number for {other_key} is {v}." for v in d_vals
            ]
            rng.shuffle(needles)
            q = f"List all 4 magic numbers associated with {target_key} in the text above, separated by commas."
            items.append(RULERItem(task="mv_niah", target_len=target_len, prompt=fit_to_length(needles, q, target_len), answers=t_vals))

        # 3. Variable Tracking (4-hop ordered assignment chain + interleaved distractor chain)
        for _ in range(samples_per_task):
            init_val = str(rng.randint(10000, 99999))
            dist_val = str(rng.randint(10000, 99999))
            vnames = rng.sample(["ALPHA", "BRAVO", "DELTA", "GAMMA", "OMEGA", "SIGMA", "THETA", "ZETA"], k=6)
            chain = [
                f"ASSIGNMENT: VAR_{vnames[0]} = {init_val}",
                f"ASSIGNMENT: VAR_{vnames[1]} = VAR_{vnames[0]}",
                f"ASSIGNMENT: VAR_{vnames[2]} = VAR_{vnames[1]}",
                f"ASSIGNMENT: VAR_{vnames[3]} = VAR_{vnames[2]}",
            ]
            distractors = [
                f"ASSIGNMENT: VAR_{vnames[4]} = {dist_val}",
                f"ASSIGNMENT: VAR_{vnames[5]} = VAR_{vnames[4]}",
            ]
            needles = list(chain)
            for d in distractors:
                needles.insert(rng.randint(0, len(needles)), d)
            q = f"Trace the variable assignments in order from top to bottom. What is the numeric value of VAR_{vnames[3]}? Reply with only the number."
            items.append(RULERItem(task="vt", target_len=target_len, prompt=fit_to_length(needles, q, target_len), answers=[init_val]))

    return items


def score_ruler_item(item: RULERItem, response: str) -> float:
    """Return 1.0 if all required ground-truth strings appear in response, or fractional match for mv_niah."""
    hits = sum(1 for ans in item.answers if ans in response)
    return hits / len(item.answers)


def load_aime25() -> list[tuple[int, str, str]]:
    """Load AIME 2025 problems (30 items) as (idx, prompt, gold_int_str)."""
    ds = load_dataset("math-ai/aime25", split="test")
    items = []
    for i, row in enumerate(ds):
        q = row["problem"].strip()
        ans = str(row["answer"]).strip()
        prompt = (
            "Solve the following AIME competition math problem step by step. "
            "Put your final integer answer (0 to 999) inside \\boxed{}.\n\n"
            f"{q}"
        )
        items.append((i, prompt, ans))
    return items


def extract_int_answer(text: str) -> str | None:
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        nums = re.findall(r"-?\d+", boxed[-1])
        if nums:
            return str(int(nums[-1]))
    nums = re.findall(r"\b\d{1,3}\b", text)
    return str(int(nums[-1])) if nums else None
