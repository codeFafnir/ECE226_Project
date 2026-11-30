"""Rotated asymmetric per-token-head fake quantization (emulates vLLM int*_per_token_head)."""

from __future__ import annotations

import torch

from abrmoe.quant.hadamard import fwht, random_signs

SIGN_SEED = 1234
SCALE_ZP_BITS = 32  # fp16 scale + fp16 zero-point per (token, head)


def effective_bits(bits: int, head_dim: int) -> float:
    """Stored bits per element including the per-(token, head) scale and zero-point."""
    return bits + SCALE_ZP_BITS / head_dim


def fake_quant(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Quantize-dequantize over the last dim: random Hadamard, min-max asymmetric, inverse."""
    d = x.shape[-1]
    signs = random_signs(d, SIGN_SEED, x.device, torch.float32)
    r = fwht(x.float() * signs, dim=-1)
    lo = r.amin(dim=-1, keepdim=True)
    hi = r.amax(dim=-1, keepdim=True)
    levels = float((1 << bits) - 1)
    scale = ((hi - lo) / levels).clamp(min=1e-8)
    q = torch.round((r - lo) / scale).clamp(0.0, levels)
    deq = q * scale + lo
    return (fwht(deq, dim=-1) * signs).to(x.dtype)
