"""nvidia/SPEED-Bench loaders (qualitative + throughput splits).

The HF parquet masks part of the rows; full data must be built with Model-Optimizer
`examples/specdec_bench/prepare_data.py --dataset speed --config <cfg|all> --output_dir <dir>`.
"""

from __future__ import annotations

import random
from pathlib import Path

from eval.datasets.schema import Prompt

SPEED_CONFIGS: tuple[str, ...] = (
    "qualitative",
    "throughput_1k",
    "throughput_2k",
    "throughput_8k",
    "throughput_16k",
    "throughput_32k",
)

MASK_MARKER = "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE"

REQUIRED_COLUMNS: tuple[str, ...] = ("question_id", "category", "turns")


def turns_to_text(turns: list[str]) -> str:
    if len(turns) == 1:
        return turns[0]
    parts: list[str] = []
    for i, t in enumerate(turns):
        role = "User" if i % 2 == 0 else "Assistant"
        parts.append(f"{role}: {t}")
    return "\n".join(parts)


def is_masked(turns: list[str]) -> bool:
    return any(MASK_MARKER in t for t in turns)


def max_tokens_for(config_name: str) -> int:
    return 256 if config_name == "qualitative" else 128


def row_to_prompt(row: dict[str, object], config_name: str) -> Prompt:
    """First turn only: SPEED-Bench turns are all user messages, generated independently."""
    missing = [c for c in REQUIRED_COLUMNS if c not in row]
    if missing:
        raise ValueError(f"SPEED-Bench row missing columns {missing}; keys={sorted(row)}")
    raw_turns = row["turns"]
    if not isinstance(raw_turns, list) or not raw_turns:
        raise ValueError(f"row {row['question_id']} has no turns")
    turns = [str(t) for t in raw_turns]
    if is_masked(turns):
        raise ValueError(
            f"row {row['question_id']} is masked; build data with Model-Optimizer prepare_data.py"
        )
    return Prompt(
        prompt_id=str(row["question_id"]),
        text=turns[0],
        category=str(row["category"]),
        sub_category=str(row.get("sub_category") or ""),
        multiturn=len(turns) > 1,
        source=str(row.get("source") or "speedbench"),
        max_tokens=max_tokens_for(config_name),
    )


def subsample_stratified(prompts: list[Prompt], n: int, seed: int) -> list[Prompt]:
    """Deterministic round-robin over categories so every category is represented."""
    if n >= len(prompts):
        return list(prompts)
    rng = random.Random(seed)
    by_cat: dict[str, list[Prompt]] = {}
    for p in prompts:
        by_cat.setdefault(p.category, []).append(p)
    for items in by_cat.values():
        rng.shuffle(items)
    cats = sorted(by_cat)
    out: list[Prompt] = []
    i = 0
    while len(out) < n:
        bucket = by_cat[cats[i % len(cats)]]
        if bucket:
            out.append(bucket.pop())
        i += 1
        if all(not b for b in by_cat.values()):
            break
    return out


def find_prepared_file(data_dir: Path, config_name: str) -> Path:
    """Locate the prepared file for a config under prepare_data.py's output dir.

    Model-Optimizer writes ``<output>/speed/<config>/test.parquet``.
    """
    files = [
        p
        for p in data_dir.rglob("*")
        if p.is_file() and p.suffix in (".jsonl", ".json", ".parquet")
    ]
    in_dir = sorted(p for p in files if p.parent.name == config_name)
    if in_dir:
        parquet = [p for p in in_dir if p.name == "test.parquet"]
        return parquet[0] if parquet else in_dir[0]
    named = sorted(p for p in files if p.stem == config_name or config_name in p.name)
    if not named:
        raise FileNotFoundError(f"no prepared file for {config_name} under {data_dir}")
    exact = [p for p in named if p.stem == config_name]
    return exact[0] if exact else named[0]


def load_speedbench_prepared(
    data_dir: Path, config_name: str, max_examples: int, seed: int
) -> list[Prompt]:
    if config_name not in SPEED_CONFIGS:
        raise ValueError(f"unknown SPEED-Bench config {config_name}")
    from datasets import load_dataset

    path = find_prepared_file(data_dir, config_name)
    kind = "parquet" if path.suffix == ".parquet" else "json"
    ds = load_dataset(kind, data_files=str(path), split="train")
    prompts = [row_to_prompt(dict(row), config_name) for row in ds]
    return subsample_stratified(prompts, max_examples, seed)


def synthetic_speedbench(n: int, category: str) -> list[Prompt]:
    """Offline-friendly stub for CI without HF download."""
    return [
        Prompt(
            prompt_id=f"syn-{i}",
            text=f"Synthetic SPEED-Bench prompt {i} in {category}. Write a short answer.",
            category=category,
            sub_category="synthetic",
            multiturn=False,
            source="synthetic",
            max_tokens=32,
        )
        for i in range(n)
    ]
