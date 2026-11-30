"""Pure block-level precision policy: saliency scores, selectors, and bit-budget accounting."""

from __future__ import annotations

import math
from typing import Literal

import torch
from pydantic import BaseModel, Field

from kvmix.quant import effective_bits

Selector = Literal["uniform", "window", "h2o", "zipcache", "keynorm", "random"]

GOLDEN = 0.6180339887
HASH_MOD = 1000003


class KvMixConfig(BaseModel):
    selector: Selector
    hi_bits: int = Field(ge=2, le=8)
    lo_bits: int = Field(ge=2, le=8)
    hi_frac: float = Field(ge=0.0, le=1.0)
    window: int = Field(gt=0)
    sink: int = Field(ge=0)
    block_size: int = Field(gt=0)
    probe_frac: float = Field(gt=0.0, le=0.5)
    seed: int

    model_config = {"frozen": True}


def hi_frac_for_budget(target_bits: float, hi_bits: int, lo_bits: int) -> float:
    """Fraction of aged blocks at hi_bits so the mean code bits equal target_bits."""
    if not lo_bits <= target_bits <= hi_bits:
        raise ValueError(f"target {target_bits} outside [{lo_bits}, {hi_bits}]")
    return (target_bits - lo_bits) / (hi_bits - lo_bits)


def aged_bits(hi_frac: float, hi_bits: int, lo_bits: int, head_dim: int) -> float:
    """Mean stored bits per element over aged blocks, scale and zero-point included."""
    return hi_frac * effective_bits(hi_bits, head_dim) + (1.0 - hi_frac) * effective_bits(lo_bits, head_dim)


def overall_bits(n_tokens: int, sink: int, window: int, aged: float) -> float:
    """Mean stored bits per element over the whole context; sink and window stay at 16."""
    full = min(n_tokens, sink + window)
    return (16.0 * full + aged * (n_tokens - full)) / n_tokens


def stable_random(block_idx: torch.Tensor, num_heads: int, salt: int, seed: int) -> torch.Tensor:
    """Deterministic pseudo-random [n, H] in [0, 1) keyed by (block, head, salt, seed)."""
    heads = torch.arange(num_heads, device=block_idx.device)
    h = (block_idx[:, None] * 73856093) ^ (heads[None, :] * 19349663) ^ (salt * 83492791 + seed)
    return (h % HASH_MOD).float() / HASH_MOD


def block_scores(
    selector: Selector,
    block_idx: torch.Tensor,
    sal_sum: torch.Tensor,
    nnz: torch.Tensor,
    key_norm: torch.Tensor,
    salt: int,
    seed: int,
) -> torch.Tensor:
    """Per (block, KV head) importance [n, H]; higher means keep more precision.

    block_idx [n]; sal_sum [n, bs, H] probe attention summed per token; nnz [n, bs] probes that
    could see each token; key_norm [n, H] mean key L2 norm per block.
    """
    n, _, heads = sal_sum.shape
    if selector == "h2o":
        return sal_sum.sum(dim=1)
    if selector == "zipcache":
        return (sal_sum / nnz.clamp(min=1.0)[:, :, None]).mean(dim=1)
    if selector == "keynorm":
        return key_norm
    if selector == "window":
        return block_idx.float()[:, None].expand(n, heads)
    if selector == "uniform":
        return ((block_idx.double() * GOLDEN) % 1.0).float()[:, None].expand(n, heads)
    return stable_random(block_idx, heads, salt, seed)


def select_hi(scores: torch.Tensor, hi_frac: float) -> torch.Tensor:
    """Bool [n, H]: top ceil(hi_frac * n) blocks per head by score (ceil keeps early blocks hi until demoted)."""
    n = scores.shape[0]
    k = min(n, math.ceil(hi_frac * n - 1e-9))
    mask = torch.zeros_like(scores, dtype=torch.bool)
    if k == 0:
        return mask
    idx = scores.topk(k, dim=0).indices
    return mask.scatter_(0, idx, True)
