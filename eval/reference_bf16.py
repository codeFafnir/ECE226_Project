"""BF16 reference dists by layer-wise teacher forcing: no BF16 server and no pinned CPU offload.

One decoder layer is GPU-resident at a time; hidden states of a group of sequences stay on the GPU.
Output rows are ReferenceItem, the same format eval.quality.score reads.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from abrmoe.model.layers import RotaryEmbedding
from abrmoe.model.loader import CheckpointReader, load_decoder_layer, load_embed, load_final
from abrmoe.quant.calibrate import attention_block, rope_and_mask, route
from abrmoe.quant.pipeline import moe_forward_bf16, read_config
from eval.continuations import Continuation, read_continuations
from eval.quality.teacher_forced import PositionDist
from eval.reference import ReferenceItem, read_reference

LOGIT_CHUNK = 1024


def topk_dists(logprobs: torch.Tensor, targets: torch.Tensor, top_k: int) -> list[PositionDist]:
    """vLLM prompt_logprobs semantics: top-K plus the actual token, 1-based rank of the actual token."""
    actual = logprobs.gather(1, targets[:, None]).squeeze(1)
    rank = (logprobs > actual[:, None]).sum(1) + 1
    vals, idx = logprobs.topk(top_k, dim=1)
    return [
        PositionDist(
            token_id=int(t),
            logprob=float(a),
            rank=int(r),
            topk={**{int(i): float(v) for i, v in zip(ix.tolist(), vs.tolist())}, int(t): float(a)},
        )
        for t, a, r, ix, vs in zip(targets.tolist(), actual.tolist(), rank.tolist(), idx, vals)
    ]


@torch.no_grad()
def reference_pass(
    model_dir: Path, items: list[Continuation], top_k: int, device: torch.device, dtype: torch.dtype
) -> list[ReferenceItem]:
    cfg = read_config(model_dir)
    reader = CheckpointReader.open(model_dir)
    emb = load_embed(reader, cfg, device, dtype)
    hs = [emb(torch.tensor([c.prompt_ids + c.ref_ids], device=device)) for c in items]
    del emb
    rotary = RotaryEmbedding(cfg).to(device)
    for li in range(cfg.num_hidden_layers):
        layer = load_decoder_layer(reader, cfg, li, device, dtype)
        for i, h in enumerate(hs):
            cos_sin, causal = rope_and_mask(cfg, rotary, h)
            a = attention_block(layer, h, cos_sin, causal)
            z = layer.post_attention_layernorm(a).reshape(-1, cfg.hidden_size)
            w, idx = route(layer, z)
            hs[i] = a + moe_forward_bf16(layer, z, w, idx).reshape_as(a)
        del layer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    norm, head = load_final(reader, cfg, device, dtype)
    out: list[ReferenceItem] = []
    for c, h in zip(items, hs):
        start = len(c.prompt_ids)
        # position p predicts token p+1, so continuation token j is scored at position start+j-1
        states = h[0, start - 1 : start - 1 + len(c.ref_ids)]
        targets = torch.tensor(c.ref_ids, device=device)
        dists: list[PositionDist] = []
        for s in range(0, len(c.ref_ids), LOGIT_CHUNK):
            lp = torch.log_softmax(head(norm(states[s : s + LOGIT_CHUNK])).float(), dim=-1)
            dists += topk_dists(lp, targets[s : s + LOGIT_CHUNK], top_k)
        out.append(ReferenceItem(
            prompt_id=c.prompt_id, category=c.category, prompt_ids=c.prompt_ids,
            ref_ids=c.ref_ids, dists=dists,
        ))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="local HF snapshot dir of the BF16 model")
    ap.add_argument("--continuations", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top-k", type=int, required=True)
    ap.add_argument("--seqs-per-pass", type=int, required=True, help="sequences per 48-layer pass (resume unit)")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r.prompt_id for r in read_reference(out)}
    todo = [c for c in read_continuations(Path(args.continuations)) if c.prompt_id not in done]
    for s in range(0, len(todo), args.seqs_per_pass):
        group = todo[s : s + args.seqs_per_pass]
        refs = reference_pass(Path(args.model_dir), group, args.top_k, torch.device("cuda"), torch.bfloat16)
        with out.open("a") as f:
            f.write("".join(r.model_dump_json() + "\n" for r in refs))
        print(f"{out}: {s + len(group)}/{len(todo)} sequences", flush=True)


if __name__ == "__main__":
    main()
