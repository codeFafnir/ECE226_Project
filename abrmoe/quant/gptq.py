"""Minimal GPTQ (IST-DASLab fasterquant-style) for residual plane building.

Reference algorithm: Frantar et al. GPTQ — column-wise quantization with Hessian
Cholesky inverse updates. This is a faithful small implementation for course use.
"""

from __future__ import annotations

import torch


def quantize_weight_2bit(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize W [out, in] to 2-bit with per-group scale/zero.

    Returns (packed_uint8 [out, in//4], scale [out, n_groups], zero [out, n_groups]).
    """
    if weight.ndim != 2:
        raise ValueError("weight must be 2D")
    out_f, in_f = weight.shape
    if in_f % group_size != 0:
        raise ValueError(f"in_features {in_f} not divisible by group_size {group_size}")
    if in_f % 4 != 0:
        raise ValueError("in_features must be divisible by 4 for 2-bit pack")

    w = weight.detach().float().clone()
    h = hessian.detach().float().clone()
    # damp
    damp = 0.01 * torch.mean(torch.diag(h))
    h.diagonal().add_(damp)
    try:
        hinv = torch.linalg.cholesky(h)
        hinv = torch.cholesky_inverse(hinv)
    except RuntimeError:
        hinv = torch.eye(in_f, device=w.device, dtype=torch.float32)

    n_groups = in_f // group_size
    scales = torch.zeros(out_f, n_groups, dtype=torch.float32, device=w.device)
    zeros = torch.zeros(out_f, n_groups, dtype=torch.float32, device=w.device)
    qweight = torch.zeros(out_f, in_f, dtype=torch.int32, device=w.device)

    for i in range(0, in_f, group_size):
        g = i // group_size
        w_g = w[:, i : i + group_size]
        # asymmetric 2-bit
        w_min = w_g.min(dim=1).values
        w_max = w_g.max(dim=1).values
        scale = ((w_max - w_min) / 3.0).clamp(min=1e-8)
        zero = torch.round(-w_min / scale).clamp(0, 3)
        scales[:, g] = scale
        zeros[:, g] = zero
        for j in range(group_size):
            col = i + j
            w_col = w[:, col]
            q = torch.clamp(torch.round(w_col / scale) + zero, 0, 3)
            qweight[:, col] = q.to(torch.int32)
            dq = scale * (q.float() - zero)
            err = w_col - dq
            # GPTQ update remaining columns
            if col + 1 < in_f:
                h_diag = hinv[col, col].clamp(min=1e-8)
                w[:, col + 1 :] -= err.unsqueeze(1) * (hinv[col, col + 1 :] / h_diag).unsqueeze(0)
            w[:, col] = dq

    packed = pack_2bit(qweight)
    return packed, scales, zeros


def pack_2bit(q: torch.Tensor) -> torch.Tensor:
    """Pack int values 0..3 along last dim into uint8 (4 values per byte)."""
    assert q.shape[-1] % 4 == 0
    q = q.to(torch.int32)
    b0 = q[..., 0::4]
    b1 = q[..., 1::4]
    b2 = q[..., 2::4]
    b3 = q[..., 3::4]
    return (b0 | (b1 << 2) | (b2 << 4) | (b3 << 6)).to(torch.uint8)


def unpack_2bit(packed: torch.Tensor, in_features: int) -> torch.Tensor:
    out = packed.shape[0]
    assert in_features % 4 == 0
    n = in_features // 4
    assert packed.shape[1] == n
    p = packed.to(torch.int32)
    cols = [
        (p >> shift) & 3 for shift in (0, 2, 4, 6)
    ]
    # interleave
    q = torch.stack(cols, dim=-1).reshape(out, in_features)
    return q


def dequant_2bit(
    packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    in_features = packed.shape[1] * 4
    q = unpack_2bit(packed, in_features).float()
    out_f = packed.shape[0]
    w = torch.empty(out_f, in_features, dtype=torch.float32, device=packed.device)
    n_groups = in_features // group_size
    for g in range(n_groups):
        i0 = g * group_size
        i1 = i0 + group_size
        w[:, i0:i1] = scales[:, g : g + 1] * (q[:, i0:i1] - zeros[:, g : g + 1])
    return w


def hqq_weight_2bit(weight: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """HQQ-style fallback: axis-wise min/max without Hessian (calibration-starved experts)."""
    out_f, in_f = weight.shape
    w = weight.detach().float()
    n_groups = in_f // group_size
    scales = torch.zeros(out_f, n_groups, device=w.device)
    zeros = torch.zeros(out_f, n_groups, device=w.device)
    qweight = torch.zeros(out_f, in_f, dtype=torch.int32, device=w.device)
    for g in range(n_groups):
        i0 = g * group_size
        i1 = i0 + group_size
        wg = w[:, i0:i1]
        w_min = wg.min(dim=1).values
        w_max = wg.max(dim=1).values
        scale = ((w_max - w_min) / 3.0).clamp(min=1e-8)
        zero = torch.round(-w_min / scale).clamp(0, 3)
        scales[:, g] = scale
        zeros[:, g] = zero
        q = torch.clamp(torch.round(wg / scale.unsqueeze(1)) + zero.unsqueeze(1), 0, 3)
        qweight[:, i0:i1] = q.to(torch.int32)
    return pack_2bit(qweight), scales, zeros
