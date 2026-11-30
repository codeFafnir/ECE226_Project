"""Build the derived vLLM checkpoint: every non-expert tensor of the BF16 model, experts left to the plane bank."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from abrmoe.model.loader import CheckpointReader
from abrmoe_vllm.runtime import AbrConfig

EXPERT_MARKER = ".mlp.experts."
SHARD_BYTES = 4 * 1024**3
SIDE_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json")


def non_expert_names(weight_map: dict[str, str]) -> list[str]:
    return sorted(n for n in weight_map if EXPERT_MARKER not in n)


def _flush(shard: dict[str, torch.Tensor], dst: Path, idx: int, total: int) -> str:
    fname = f"model-{idx:05d}-of-{total:05d}.safetensors"
    save_file(shard, str(dst / fname), metadata={"format": "pt"})
    return fname


def build(src: Path, dst: Path, abr: AbrConfig) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    weight_map = CheckpointReader.open(src).weight_map
    names = non_expert_names(weight_map)

    # first pass: size-based shard assignment
    handles: dict[str, object] = {}

    def tensor(name: str) -> torch.Tensor:
        f = weight_map[name]
        if f not in handles:
            handles[f] = safe_open(str(src / f), framework="pt", device="cpu")
        return handles[f].get_tensor(name)  # type: ignore[attr-defined]

    groups: list[list[str]] = [[]]
    size = 0
    for n in names:
        nbytes = tensor(n).numel() * tensor(n).element_size()
        if size + nbytes > SHARD_BYTES and groups[-1]:
            groups.append([])
            size = 0
        groups[-1].append(n)
        size += nbytes
    new_map: dict[str, str] = {}
    for i, group in enumerate(groups, start=1):
        fname = _flush({n: tensor(n).contiguous() for n in group}, dst, i, len(groups))
        new_map.update({n: fname for n in group})
    (dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": new_map}, indent=2))

    config = json.loads((src / "config.json").read_text())
    config["quantization_config"] = {"quant_method": "abrmoe", **abr.model_dump()}
    (dst / "config.json").write_text(json.dumps(config, indent=2))
    for side in SIDE_FILES:
        if (src / side).exists():
            shutil.copy2(src / side, dst / side)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--abr-config", type=Path, required=True, help="AbrConfig JSON (bank_dir, policy, slots, ...)")
    args = ap.parse_args()
    abr = AbrConfig.model_validate_json(args.abr_config.read_text())
    build(args.src, args.dst, abr)
    print(f"derived checkpoint at {args.dst}")


if __name__ == "__main__":
    main()
