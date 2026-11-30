"""Offline quantization: layer-wise calibration -> Hadamard+GPTQ residual planes -> plane bank."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from abrmoe.model.config import ModelConfig, config_from_hf_dict
from abrmoe.model.layers import RotaryEmbedding
from abrmoe.model.loader import CheckpointReader, load_decoder_layer, load_embed
from abrmoe.quant.bank import BankMeta, PlaneBank, layer_signs
from abrmoe.quant.calibrate import (
    HessianAccum,
    accumulate_hessians,
    attention_block,
    rope_and_mask,
    route,
    sequence_chunks,
)
from abrmoe.quant.expert_planes import NUM_PLANES, build_batched_planes
from abrmoe.quant.hadamard import apply_incoherence_activation
from abrmoe.quant.layout import pack_rows


def read_config(model_dir: Path) -> ModelConfig:
    return config_from_hf_dict(json.loads((model_dir / "config.json").read_text()))


def moe_forward_bf16(
    layer: object, z_flat: torch.Tensor, weights: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    return layer.mlp.experts.forward(0, z_flat, idx, weights)  # type: ignore[attr-defined]


def quantize_layer(
    acc: HessianAccum,
    layer: object,
    meta: BankMeta,
    layer_idx: int,
    bank: PlaneBank,
    min_tokens: int,
    expert_chunk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize all experts of one layer; returns (epsilon [E, 4] for gate_up+down, starved [E])."""
    cfg_bank = layer.mlp.experts.backend.layers[0]  # type: ignore[attr-defined]
    device = acc.h_gu.device
    sh, si = layer_signs(meta, layer_idx, device)
    h_gu, h_dn, starved = acc.normalized(min_tokens)
    w_gu = apply_incoherence_activation(cfg_bank.gate_up_proj.float(), sh, meta.input_block)
    w_dn = apply_incoherence_activation(cfg_bank.down_proj.float(), si, meta.input_block)
    e_total = meta.num_experts
    rows_by_plane: list[list[torch.Tensor]] = [[] for _ in range(NUM_PLANES)]
    eps_parts: list[torch.Tensor] = []
    for s in range(0, e_total, expert_chunk):
        sl = slice(s, min(s + expert_chunk, e_total))
        gu = build_batched_planes(w_gu[sl], h_gu[sl], meta.group_size)
        dn = build_batched_planes(w_dn[sl], h_dn[sl], meta.group_size)
        for p in range(NUM_PLANES):
            rows_by_plane[p].append(pack_rows(meta.layout, gu.planes[p], dn.planes[p]).cpu())
        # one scalar per expert/rung: output-energy-weighted mean of the two matrices' epsilons
        eps_parts.append(
            (gu.epsilon * gu.energy[:, None] + dn.epsilon * dn.energy[:, None])
            / (gu.energy + dn.energy)[:, None]
        )
    for p in range(NUM_PLANES):
        bank.write_layer(layer_idx, p, torch.cat(rows_by_plane[p]))
    return torch.cat(eps_parts).cpu(), starved.cpu()


@torch.no_grad()
def quantize_model(
    model_dir: Path,
    out_dir: Path,
    calib_ids: torch.Tensor,
    group_size: int,
    input_block: int,
    seed: int,
    min_tokens: int,
    expert_chunk: int,
    seq_chunk: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Path:
    cfg = read_config(model_dir)
    reader = CheckpointReader.open(model_dir)
    layout_meta = BankMeta(
        num_layers=cfg.num_hidden_layers, num_experts=cfg.num_experts,
        hidden=cfg.hidden_size, inter=cfg.moe_intermediate_size, group_size=group_size,
        input_block=input_block, seed=seed, row_bytes=0,
    )
    meta = layout_meta.model_copy(update={"row_bytes": layout_meta.layout.row_bytes})
    done_path = out_dir / "done_layers.json"
    done: set[int] = set(json.loads(done_path.read_text())) if done_path.exists() else set()
    bank = PlaneBank.open(out_dir, "r+") if done else PlaneBank.create(out_dir, meta)
    eps_path, starved_path = out_dir / "epsilon.pt", out_dir / "starved.pt"
    eps_all = (
        torch.load(eps_path) if eps_path.exists()
        else torch.zeros(cfg.num_hidden_layers, cfg.num_experts, NUM_PLANES + 1)
    )
    starved_all = (
        torch.load(starved_path) if starved_path.exists()
        else torch.zeros(cfg.num_hidden_layers, cfg.num_experts, dtype=torch.bool)
    )

    emb = load_embed(reader, cfg, device, dtype)
    hidden = emb(calib_ids.to(device))
    del emb
    rotary = RotaryEmbedding(cfg).to(device)
    chunks = sequence_chunks(hidden.shape[0], seq_chunk)
    for li in range(cfg.num_hidden_layers):
        layer = load_decoder_layer(reader, cfg, li, device, dtype)
        acc = HessianAccum(cfg, device) if li not in done else None
        sh, si = layer_signs(meta, li, device)
        for sl in chunks:
            cos_sin, causal = rope_and_mask(cfg, rotary, hidden[sl])
            h = attention_block(layer, hidden[sl], cos_sin, causal)
            z = layer.post_attention_layernorm(h)
            z_flat = z.reshape(-1, cfg.hidden_size)
            weights, idx = route(layer, z_flat)
            if acc is not None:
                accumulate_hessians(acc, layer, z_flat, idx, sh, si, input_block, input_block)
            moe = moe_forward_bf16(layer, z_flat, weights, idx).reshape_as(h)
            hidden[sl] = h + moe
        if acc is not None:
            eps, starved = quantize_layer(acc, layer, meta, li, bank, min_tokens, expert_chunk)
            eps_all[li], starved_all[li] = eps, starved
            bank.flush()
            done.add(li)
            done_path.write_text(json.dumps(sorted(done)))
            torch.save(eps_all, eps_path)
            torch.save(starved_all, starved_path)
            print(f"layer {li}: eps rung1/2/3 mean = "
                  f"{[round(float(x), 4) for x in eps_all[li].mean(0)[1:]]} starved={int(starved.sum())}")
        del layer, acc
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out_dir


def wikitext_ids(tokenizer_name: str, split: str, n_seq: int, seq_len: int, seed: int) -> torch.Tensor:
    """Contiguous seq_len windows from a wikitext-2 split, chosen with a fixed seed."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split=split)["text"])
    ids = AutoTokenizer.from_pretrained(tokenizer_name)(text, return_tensors="pt")["input_ids"][0]
    n_windows = ids.numel() // seq_len
    if n_windows < n_seq:
        raise ValueError(f"split {split} has {n_windows} windows of {seq_len}, need {n_seq}")
    g = torch.Generator().manual_seed(seed)
    pick = torch.randperm(n_windows, generator=g)[:n_seq]
    return torch.stack([ids[i * seq_len : (i + 1) * seq_len] for i in pick.tolist()])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="local HF snapshot dir of Qwen3-30B-A3B")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-seq", type=int, required=True)
    ap.add_argument("--seq-len", type=int, required=True)
    ap.add_argument("--group-size", type=int, required=True)
    ap.add_argument("--input-block", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--min-tokens", type=int, required=True)
    ap.add_argument("--expert-chunk", type=int, required=True)
    ap.add_argument("--seq-chunk", type=int, required=True)
    args = ap.parse_args()
    ids = wikitext_ids(args.model_dir, "train", args.n_seq, args.seq_len, args.seed)
    print(quantize_model(
        Path(args.model_dir), Path(args.out_dir), ids, args.group_size, args.input_block,
        args.seed, args.min_tokens, args.expert_chunk, args.seq_chunk,
        torch.device("cuda"), torch.bfloat16,
    ))


if __name__ == "__main__":
    main()
