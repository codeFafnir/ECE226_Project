"""GPTQ (Frantar et al.) for residual plane building, batched over experts."""

from __future__ import annotations

import torch


def quantize_weight_2bit_batched(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    group_size: int,
    clip: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched GPTQ: W [B, out, in], H [B, in, in] -> (packed [B,out,in//4], scale, zero [B,out,G]).

    Canonical GPTQ: upper Cholesky factor of H^-1, per-group asymmetric 2-bit grid fixed from the
    original weights shrunk by `clip` about the midpoint (clip < 1 keeps GPTQ feedback from
    saturating the 4-level grid, which is what lets residual planes shrink the error), lazy block
    updates with block == group_size.
    """
    if weight.ndim != 3 or hessian.ndim != 3:
        raise ValueError("weight must be [B,out,in] and hessian [B,in,in]")
    b, out_f, in_f = weight.shape
    if hessian.shape != (b, in_f, in_f):
        raise ValueError(f"hessian {tuple(hessian.shape)} != {(b, in_f, in_f)}")
    if in_f % group_size != 0 or in_f % 4 != 0:
        raise ValueError(f"in_features {in_f} must divide by group_size {group_size} and 4")

    w_orig = weight.detach().float().clone()
    w = w_orig.clone()
    h = hessian.detach().float().clone()
    diag = torch.diagonal(h, dim1=-2, dim2=-1)
    dead = diag == 0
    idx = torch.arange(in_f, device=h.device)
    h[:, idx, idx] = torch.where(dead, torch.ones_like(diag), diag)
    w = w.masked_fill(dead.unsqueeze(1), 0.0)
    w_orig = w_orig.masked_fill(dead.unsqueeze(1), 0.0)
    damp = 0.01 * torch.diagonal(h, dim1=-2, dim2=-1).mean(dim=-1)
    h[:, idx, idx] += damp.unsqueeze(-1)
    chol, info = torch.linalg.cholesky_ex(h)
    if bool((info != 0).any()):
        bad = torch.nonzero(info != 0).flatten().tolist()
        raise ValueError(f"Hessian not positive definite after damping for batch items {bad}")
    u = torch.linalg.cholesky(torch.cholesky_inverse(chol), upper=True)

    n_groups = in_f // group_size
    scales = torch.zeros(b, out_f, n_groups, device=w.device)
    zeros = torch.zeros(b, out_f, n_groups, device=w.device)
    q_all = torch.zeros(b, out_f, in_f, dtype=torch.int32, device=w.device)
    for g in range(n_groups):
        i1, i2 = g * group_size, (g + 1) * group_size
        w1 = w[:, :, i1:i2].clone()
        u1 = u[:, i1:i2, i1:i2]
        err1 = torch.zeros_like(w1)
        # grid from the original weights: error-updated weights widen the range and hurt at 2 bits
        w_min = w_orig[:, :, i1:i2].min(dim=-1).values
        w_max = w_orig[:, :, i1:i2].max(dim=-1).values
        mid, half = (w_max + w_min) / 2, (w_max - w_min) / 2 * clip
        w_min, w_max = mid - half, mid + half
        scale = ((w_max - w_min) / 3.0).clamp(min=1e-8)
        zero = torch.round(-w_min / scale).clamp(0, 3)
        scales[:, :, g] = scale
        zeros[:, :, g] = zero
        for j in range(group_size):
            col = w1[:, :, j]
            q = torch.clamp(torch.round(col / scale) + zero, 0, 3)
            dq = scale * (q - zero)
            d = u1[:, j, j].unsqueeze(-1)
            err = (col - dq) / d
            w1[:, :, j:] -= err.unsqueeze(-1) * u1[:, j, j:].unsqueeze(1)
            err1[:, :, j] = err
            q_all[:, :, i1 + j] = q.to(torch.int32)
        if i2 < in_f:
            w[:, :, i2:] -= torch.bmm(err1, u[:, i1:i2, i2:])
    return pack_2bit(q_all), scales, zeros


def quantize_weight_2bit(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    group_size: int,
    clip: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-matrix GPTQ: W [out, in] -> (packed [out, in//4], scale, zero [out, G])."""
    if weight.ndim != 2:
        raise ValueError("weight must be 2D")
    p, s, z = quantize_weight_2bit_batched(weight.unsqueeze(0), hessian.unsqueeze(0), group_size, clip)
    return p[0], s[0], z[0]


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


def dequant_2bit_batched(
    packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """packed [B,O,I//4] uint8, scales/zeros [B,O,G] -> float32 [B,O,I]."""
    shifts = torch.tensor([0, 2, 4, 6], device=packed.device, dtype=torch.int32)
    q = ((packed.to(torch.int32).unsqueeze(-1) >> shifts) & 3).reshape(*packed.shape[:-1], -1)
    b, o, i = q.shape
    qg = q.reshape(b, o, i // group_size, group_size).float()
    w = scales.float().unsqueeze(-1) * (qg - zeros.float().unsqueeze(-1))
    return w.reshape(b, o, i)
