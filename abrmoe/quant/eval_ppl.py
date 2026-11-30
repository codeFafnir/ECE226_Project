"""Perplexity of BF16 vs plane-served experts at each rung (layer-wise; model never fully resident).

variant 0 = BF16 experts; variant r in 1..3 = experts reconstructed from the first r stored planes,
evaluated with rotated activations. Reads the on-disk bank, so pack/unpack fidelity is part of the gate.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from abrmoe.kernels.nested_moe import rotated_nested_moe_reference
from abrmoe.model.layers import RotaryEmbedding
from abrmoe.model.loader import CheckpointReader, load_decoder_layer, load_embed, load_final
from abrmoe.quant.bank import NUM_PLANES, BankMeta, PlaneBank, layer_signs
from abrmoe.quant.calibrate import attention_block, rope_and_mask, route
from abrmoe.quant.gptq import dequant_2bit_batched
from abrmoe.quant.layout import unpack_rows
from abrmoe.quant.pipeline import moe_forward_bf16, read_config, wikitext_ids


def cumulative_dequant(
    bank: PlaneBank, meta: BankMeta, layer: int, device: torch.device, rungs: list[int]
) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """rung -> (gu_deq [E,2I,H], dn_deq [E,H,I]) float32 in the rotated bases."""
    out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    gu_acc: torch.Tensor | None = None
    dn_acc: torch.Tensor | None = None
    for p in range(max(rungs)):
        rows = bank.read_layer(layer, p).to(device)
        gu, dn = unpack_rows(meta.layout, rows)
        gd = dequant_2bit_batched(gu.packed, gu.scales, gu.zeros, meta.group_size)
        dd = dequant_2bit_batched(dn.packed, dn.scales, dn.zeros, meta.group_size)
        gu_acc = gd if gu_acc is None else gu_acc + gd
        dn_acc = dd if dn_acc is None else dn_acc + dd
        if p + 1 in rungs:
            out[p + 1] = (gu_acc.clone(), dn_acc.clone())
    return out


@torch.no_grad()
def perplexity_variants(
    model_dir: Path,
    bank_dir: Path,
    eval_ids: torch.Tensor,
    variants: list[int],
    seq_chunk: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[int, float]:
    cfg = read_config(model_dir)
    reader = CheckpointReader.open(model_dir)
    bank = PlaneBank.open(bank_dir, "r")
    meta = bank.meta
    rungs = [v for v in variants if v > 0]
    if any(r > NUM_PLANES for r in rungs):
        raise ValueError(f"rung > {NUM_PLANES}")
    emb = load_embed(reader, cfg, device, dtype)
    base = emb(eval_ids.to(device))
    del emb
    streams = {v: base.clone() for v in variants}
    rotary = RotaryEmbedding(cfg).to(device)
    for li in range(cfg.num_hidden_layers):
        layer = load_decoder_layer(reader, cfg, li, device, dtype)
        sh, si = layer_signs(meta, li, device)
        deq = cumulative_dequant(bank, meta, li, device, rungs) if rungs else {}
        for v in variants:
            h_all = streams[v]
            for s in range(0, h_all.shape[0], seq_chunk):
                h0 = h_all[s : s + seq_chunk]
                cos_sin, causal = rope_and_mask(cfg, rotary, h0)
                h = attention_block(layer, h0, cos_sin, causal)
                z_flat = layer.post_attention_layernorm(h).reshape(-1, cfg.hidden_size)
                w, idx = route(layer, z_flat)
                if v == 0:
                    moe = moe_forward_bf16(layer, z_flat, w, idx)
                else:
                    gu_deq, dn_deq = deq[v]
                    moe = rotated_nested_moe_reference(
                        z_flat, idx, w, gu_deq, dn_deq, sh, si, meta.input_block, meta.input_block
                    )
                h_all[s : s + seq_chunk] = h + moe.reshape_as(h)
        del layer, deq
        if device.type == "cuda":
            torch.cuda.empty_cache()

    norm, head = load_final(reader, cfg, device, dtype)
    result: dict[int, float] = {}
    for v in variants:
        nll, n = 0.0, 0
        for i in range(streams[v].shape[0]):
            logits = head(norm(streams[v][i : i + 1])).float()
            tgt = eval_ids[i : i + 1, 1:].to(device)
            nll += F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                   reduction="sum").item()
            n += tgt.numel()
        result[v] = math.exp(nll / n)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--bank-dir", required=True)
    ap.add_argument("--n-seq", type=int, required=True)
    ap.add_argument("--seq-len", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--seq-chunk", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ids = wikitext_ids(args.model_dir, "test", args.n_seq, args.seq_len, args.seed)
    res = perplexity_variants(
        Path(args.model_dir), Path(args.bank_dir), ids, [0, 1, 2, 3], args.seq_chunk,
        torch.device("cuda"), torch.bfloat16,
    )
    Path(args.out).write_text(json.dumps({"ppl_by_rung": res}, indent=2))
    print(res)


if __name__ == "__main__":
    main()
