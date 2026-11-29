"""nvidia/SPEED-Bench loaders (qualitative + throughput splits)."""

from __future__ import annotations

from eval.datasets.schema import Prompt


SPEED_CONFIGS: tuple[str, ...] = (
    "qualitative",
    "throughput_1k",
    "throughput_2k",
    "throughput_8k",
    "throughput_16k",
    "throughput_32k",
)


def turns_to_text(turns: list[str]) -> str:
    if len(turns) == 1:
        return turns[0]
    parts: list[str] = []
    for i, t in enumerate(turns):
        role = "User" if i % 2 == 0 else "Assistant"
        parts.append(f"{role}: {t}")
    return "\n".join(parts)


def load_speedbench(
    config_name: str,
    split: str,
    max_examples: int,
) -> list[Prompt]:
    if config_name not in SPEED_CONFIGS:
        raise ValueError(f"unknown SPEED-Bench config {config_name}")
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise RuntimeError("datasets package required for SPEED-Bench") from e

    ds = load_dataset("nvidia/SPEED-Bench", config_name, split=split)
    out: list[Prompt] = []
    for i, row in enumerate(ds):
        if i >= max_examples:
            break
        turns = list(row["turns"])
        out.append(
            Prompt(
                prompt_id=str(row["question_id"]),
                text=turns_to_text(turns),
                category=str(row["category"]),
                sub_category=str(row["sub_category"]),
                multiturn=bool(row["multiturn"]),
                source=str(row.get("source", "speedbench")),
                max_tokens=256 if config_name == "qualitative" else 128,
            )
        )
    return out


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
