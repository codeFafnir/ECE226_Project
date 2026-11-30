"""Nested residual 2-bit plane builder for one expert weight matrix."""

from __future__ import annotations

from pydantic import BaseModel, Field

import torch

from abrmoe.quant.expert_planes import PLANE_CLIPS
from abrmoe.quant.gptq import dequant_2bit, hqq_weight_2bit, quantize_weight_2bit
from abrmoe.quant.hadamard import apply_incoherence_weight, random_signs


class PlaneBundle(BaseModel):
    model_config = {"arbitrary_types_allowed": True, "frozen": True}

    packed: list[torch.Tensor]  # length 3
    scales: list[torch.Tensor]
    zeros: list[torch.Tensor]
    epsilon: list[float]
    signs: torch.Tensor
    group_size: int


def relative_error(ref: torch.Tensor, hat: torch.Tensor) -> float:
    num = torch.linalg.norm(ref - hat).item()
    den = torch.linalg.norm(ref).item() + 1e-12
    return (num / den) ** 2


def build_residual_planes(
    weight: torch.Tensor,
    hessian: torch.Tensor | None,
    group_size: int,
    seed: int,
    min_hess_tokens: int,
    calib_tokens: int,
    input_block: int,
) -> PlaneBundle:
    """Build P0,P1,P2 residual planes for W [out, in]."""
    signs = random_signs(weight.shape[1], seed, weight.device, weight.dtype)
    w = apply_incoherence_weight(weight.float(), signs.float(), "input", input_block)

    packed_l: list[torch.Tensor] = []
    scales_l: list[torch.Tensor] = []
    zeros_l: list[torch.Tensor] = []
    residual = w.clone()
    reconstructed = torch.zeros_like(w)
    epsilons: list[float] = [1.0]  # rung 0 = absent

    for plane in range(3):
        use_gptq = hessian is not None and calib_tokens >= min_hess_tokens
        if use_gptq:
            assert hessian is not None
            p, s, z = quantize_weight_2bit(residual, hessian, group_size, PLANE_CLIPS[plane])
        else:
            p, s, z = hqq_weight_2bit(residual, group_size)
        dq = dequant_2bit(p, s, z, group_size)
        reconstructed = reconstructed + dq
        residual = w - reconstructed
        packed_l.append(p)
        scales_l.append(s)
        zeros_l.append(z)
        epsilons.append(relative_error(w, reconstructed))

    return PlaneBundle(
        packed=packed_l,
        scales=scales_l,
        zeros=zeros_l,
        epsilon=epsilons,
        signs=signs,
        group_size=group_size,
    )


def dequant_prefix(bundle: PlaneBundle, rung: int) -> torch.Tensor:
    """Sum planes 0..rung-1."""
    if rung <= 0:
        raise ValueError("rung must be >= 1 for a prefix")
    acc = None
    for p in range(rung):
        dq = dequant_2bit(bundle.packed[p], bundle.scales[p], bundle.zeros[p], bundle.group_size)
        acc = dq if acc is None else acc + dq
    assert acc is not None
    return acc


class PlaneBankMeta(BaseModel):
    num_layers: int
    num_experts: int
    out_features: int
    in_features: int
    group_size: int
    plane: int
    row_bytes: int = Field(gt=0)
