"""FWHT / block-Hadamard for incoherence processing (QuaRot/QuIP# style)."""

from __future__ import annotations

import math

import torch


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def fwht(x: torch.Tensor, dim: int) -> torch.Tensor:
    """In-place-safe Fast Walsh-Hadamard Transform along dim; scaled by 1/sqrt(n)."""
    n = x.shape[dim]
    if not is_power_of_two(n):
        raise ValueError(f"FWHT length must be power of two, got {n}")
    y = x.transpose(dim, -1).contiguous()
    flat = y.reshape(-1, n)
    h = 1
    while h < n:
        flat = flat.view(-1, n // (2 * h), 2, h)
        a = flat[:, :, 0, :]
        b = flat[:, :, 1, :]
        flat = torch.stack((a + b, a - b), dim=2).reshape(-1, n)
        h *= 2
    flat = flat / math.sqrt(n)
    y = flat.view(y.shape)
    return y.transpose(dim, -1).contiguous()


def block_hadamard(x: torch.Tensor, block: int, dim: int) -> torch.Tensor:
    """Apply FWHT independently on contiguous blocks of size `block` along dim."""
    n = x.shape[dim]
    if n % block != 0:
        raise ValueError(f"dim size {n} not divisible by block {block}")
    x2 = x.transpose(dim, -1)
    shape = x2.shape
    x2 = x2.reshape(-1, n // block, block)
    out = fwht(x2, dim=-1)
    out = out.reshape(shape)
    return out.transpose(dim, -1).contiguous()


def random_signs(n: int, seed: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    s = torch.randint(0, 2, (n,), generator=g) * 2 - 1
    return s.to(device=device, dtype=dtype)


def apply_incoherence_weight(
    weight: torch.Tensor,
    signs: torch.Tensor,
    mode: str,
    block: int,
) -> torch.Tensor:
    """Fold random Hadamard into weight rows/cols.

    weight: [out, in]
    mode: 'input' applies H on input dim (right-multiply style via transforming cols).
    """
    w = weight * signs  # diagonal sign
    if mode == "input":
        if is_power_of_two(w.shape[1]):
            return fwht(w, dim=1)
        return block_hadamard(w, block, dim=1)
    if mode == "output":
        if is_power_of_two(w.shape[0]):
            return fwht(w, dim=0)
        return block_hadamard(w, block, dim=0)
    raise ValueError(f"unknown mode {mode}")


def apply_incoherence_activation(x: torch.Tensor, signs: torch.Tensor, block: int) -> torch.Tensor:
    """Rotate activations [..., in] so that (x'·W'^T) == (x·W^T) for W' from apply_incoherence_weight."""
    xs = x * signs
    if is_power_of_two(xs.shape[-1]):
        return fwht(xs, dim=-1)
    return block_hadamard(xs, block, dim=-1)
