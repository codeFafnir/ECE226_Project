"""Attention-guided tiering of a paged KV cache: probe saliency, then in-place fake quantization.

kv_cache layout is [2, num_blocks, block_size, num_kv_heads, head_dim] (K then V).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from kvmix.policy import KvMixConfig, block_scores, select_hi
from kvmix.quant import fake_quant

TIER_NEW, TIER_HI, TIER_LO = 0, 1, 2


@dataclass
class ReqState:
    """Per (request, layer) mutable state: block tiers and probe attention accumulators."""

    tier: torch.Tensor  # [max_blocks, H] int8
    sal_sum: torch.Tensor  # [max_blocks * bs, H] float32
    nnz: torch.Tensor  # [max_blocks * bs] float32


def new_state(max_blocks: int, block_size: int, heads: int, device: torch.device) -> ReqState:
    return ReqState(
        tier=torch.zeros(max_blocks, heads, dtype=torch.int8, device=device),
        sal_sum=torch.zeros(max_blocks * block_size, heads, device=device),
        nnz=torch.zeros(max_blocks * block_size, device=device),
    )


def probe_saliency(
    q: torch.Tensor, k: torch.Tensor, pos: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention mass each cached token receives from probe queries.

    q [P, Hq, D], k [S, H, D], pos [P] absolute query positions.
    Returns (sum over probes of attention averaged over the query group [S, H], nnz [S]).
    """
    p, hq, d = q.shape
    s, h, _ = k.shape
    qg = q.float().reshape(p, h, hq // h, d)
    logits = torch.einsum("phgd,shd->phgs", qg, k.float()) * scale
    visible = torch.arange(s, device=q.device)[None, :] <= pos[:, None]
    logits = logits.masked_fill(~visible[:, None, None, :], float("-inf"))
    attn = logits.softmax(dim=-1).mean(dim=2)
    return attn.sum(dim=0).transpose(0, 1), visible.sum(dim=0).float()


def choose_probes(q_len: int, probe_frac: float, seed: int) -> torch.Tensor:
    """ZipCache probe set: the most recent and a random subset of the chunk, each probe_frac/2."""
    n_each = max(1, math.ceil(probe_frac / 2 * q_len))
    g = torch.Generator().manual_seed(seed)
    recent = torch.arange(max(0, q_len - n_each), q_len)
    rand = torch.randperm(q_len, generator=g)[:n_each]
    return torch.unique(torch.cat([recent, rand]))


def _requant(kv_cache: torch.Tensor, ids: torch.Tensor, head_mask: torch.Tensor, bits: int) -> None:
    """Fake-quantize the (block, head) pairs selected by head_mask [n, H] in place."""
    rows = head_mask.any(dim=1)
    if not bool(rows.any()):
        return
    sub = ids[rows]
    m = head_mask[rows][None, :, None, :, None]
    x = kv_cache[:, sub]
    kv_cache[:, sub] = torch.where(m, fake_quant(x, bits), x)


def apply_step(
    cfg: KvMixConfig,
    kv_cache: torch.Tensor,
    blocks: torch.Tensor,
    seq_len: int,
    q: torch.Tensor,
    scale: float,
    salt: int,
    state: ReqState,
) -> None:
    """One attention call for one request: update saliency, then (re)tier blocks that left the window.

    blocks [>= ceil(seq_len/bs)] physical block ids of this request; q [q_len, Hq, D] roped queries
    of this call, which occupy the last q_len positions. Mutates kv_cache and state.
    """
    bs = cfg.block_size
    q_len, _, _ = q.shape
    n_blocks = math.ceil(seq_len / bs)
    k = kv_cache[0, blocks[:n_blocks]].reshape(n_blocks * bs, *kv_cache.shape[3:])[:seq_len]
    probes = choose_probes(q_len, cfg.probe_frac, cfg.seed + salt * 7919 + seq_len).to(q.device)
    pos = seq_len - q_len + probes
    sal, nnz = probe_saliency(q[probes], k, pos, scale)
    state.sal_sum[:seq_len] += sal
    state.nnz[:seq_len] += nnz

    first = math.ceil(cfg.sink / bs)
    last = seq_len // bs - math.ceil(cfg.window / bs)
    if last <= first:
        return
    idx = torch.arange(first, last, device=q.device)
    n, heads = idx.numel(), k.shape[1]
    span = slice(first * bs, last * bs)
    key_norm = k[span].float().norm(dim=-1).reshape(n, bs, heads).mean(dim=1)
    scores = block_scores(
        cfg.selector, idx, state.sal_sum[span].reshape(n, bs, heads),
        state.nnz[span].reshape(n, bs), key_norm, salt, cfg.seed,
    )
    want_hi = select_hi(scores, cfg.hi_frac)
    tier = state.tier[idx]
    fresh = tier == TIER_NEW
    to_hi = fresh & want_hi
    to_lo = (fresh & ~want_hi) | ((tier == TIER_HI) & ~want_hi)
    ids = blocks[idx]
    _requant(kv_cache, ids, to_hi, cfg.hi_bits)
    _requant(kv_cache, ids, to_lo, cfg.lo_bits)
    state.tier[idx] = torch.where(to_hi, TIER_HI, torch.where(to_lo, TIER_LO, tier)).to(torch.int8)


def tier_counts(state: ReqState, n_blocks: int) -> tuple[int, int, int]:
    """(untouched, hi, lo) counts in (block, head) units over the first n_blocks."""
    t = state.tier[:n_blocks]
    return int((t == TIER_NEW).sum()), int((t == TIER_HI).sum()), int((t == TIER_LO).sum())
