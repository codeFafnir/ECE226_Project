"""Batched nested residual 2-bit planes for all experts of one layer (rotated domain)."""

from __future__ import annotations

import torch

from abrmoe.quant.gptq import dequant_2bit_batched, quantize_weight_2bit_batched
from abrmoe.quant.layout import QuantMat

NUM_PLANES = 3
# Per-plane grid clip: measured on correlated Hessians (rung eps 0.09/0.025/0.007 vs 0.14/0.13/0.12 unclipped).
PLANE_CLIPS = (0.7, 0.4, 0.3)


class BatchedPlanes:
    """planes[p]: QuantMat batch for plane p.

    epsilon [B, NUM_PLANES+1]: Hessian-weighted relative output error tr(E H E^T)/tr(W H W^T)
    (rung 0 = 1.0); energy [B]: tr(W H W^T), used to combine matrices.
    """

    def __init__(self, planes: list[QuantMat], epsilon: torch.Tensor, energy: torch.Tensor) -> None:
        self.planes = planes
        self.epsilon = epsilon
        self.energy = energy


def _quad(w: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """tr(W H W^T) per batch item."""
    return torch.einsum("boi,bij,boj->b", w, h, w)


def build_batched_planes(
    w_rot: torch.Tensor, hessian: torch.Tensor, group_size: int
) -> BatchedPlanes:
    """Residual GPTQ planes for W' [B,O,I] with Hessians [B,I,I] in the rotated input basis.

    Stored precision (fp16 scale, uint8 zero) is used when forming the residual so that epsilon
    and later planes reflect exactly what is persisted. Epsilon is measured in the output domain
    (Hessian-weighted) because GPTQ minimizes that, not the plain weight error.
    """
    b = w_rot.shape[0]
    w = w_rot.float()
    recon = torch.zeros_like(w)
    planes: list[QuantMat] = []
    eps = torch.ones(b, NUM_PLANES + 1, device=w.device)
    energy = _quad(w, hessian.float()).clamp(min=1e-20)
    for p in range(NUM_PLANES):
        packed, scales, zeros = quantize_weight_2bit_batched(w - recon, hessian, group_size, PLANE_CLIPS[p])
        scales16 = scales.to(torch.float16)
        zeros8 = zeros.to(torch.uint8)
        recon = recon + dequant_2bit_batched(packed, scales16, zeros8, group_size)
        eps[:, p + 1] = _quad(w - recon, hessian.float()) / energy
        planes.append(QuantMat(packed=packed, scales=scales16, zeros=zeros8))
    return BatchedPlanes(planes, eps, energy)


def dequant_prefix_batched(
    planes: list[QuantMat], rung: int, group_size: int
) -> torch.Tensor:
    """Sum of the first `rung` planes -> float32 [B,O,I] in the rotated basis."""
    if not 1 <= rung <= len(planes):
        raise ValueError(f"rung {rung} outside 1..{len(planes)}")
    acc = dequant_2bit_batched(planes[0].packed, planes[0].scales, planes[0].zeros, group_size)
    for p in range(1, rung):
        acc = acc + dequant_2bit_batched(
            planes[p].packed, planes[p].scales, planes[p].zeros, group_size
        )
    return acc
