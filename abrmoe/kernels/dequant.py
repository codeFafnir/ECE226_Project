"""Nested-plane row dequantization: sum of the first `rung` planes per expert, in the rotated basis.

`dequant_rows_prefix` is the portable torch path (CPU/GPU). `dequant_rows_prefix_triton` is the
fused CUDA path; it must match the torch path (checked by tests on a GPU host).
"""

from __future__ import annotations

import torch

from abrmoe.quant.gptq import dequant_2bit_batched
from abrmoe.quant.layout import PlaneRowLayout, QuantMat, unpack_rows


def _planes_to_mats(
    layout: PlaneRowLayout, rows_by_plane: list[torch.Tensor]
) -> list[tuple[QuantMat, QuantMat]]:
    return [unpack_rows(layout, rows) for rows in rows_by_plane]


def dequant_rows_prefix(
    layout: PlaneRowLayout,
    rows_by_plane: list[torch.Tensor],
    rungs: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """rows_by_plane[p]: uint8 [n,row_bytes] (content ignored where rung<=p); rungs [n] in 1..P.

    Returns (gu [n,2I,H], dn [n,H,I]) in `dtype`.
    """
    mats = _planes_to_mats(layout, rows_by_plane)
    gu_acc: torch.Tensor | None = None
    dn_acc: torch.Tensor | None = None
    for p, (gu, dn) in enumerate(mats):
        keep = (rungs > p).to(torch.float32).view(-1, 1, 1)
        g = dequant_2bit_batched(gu.packed, gu.scales, gu.zeros, layout.group_size) * keep
        d = dequant_2bit_batched(dn.packed, dn.scales, dn.zeros, layout.group_size) * keep
        gu_acc = g if gu_acc is None else gu_acc + g
        dn_acc = d if dn_acc is None else dn_acc + d
    assert gu_acc is not None and dn_acc is not None
    return gu_acc.to(dtype), dn_acc.to(dtype)


def triton_available() -> bool:
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available()


def _build_kernel():  # type: ignore[no-untyped-def]
    import triton
    import triton.language as tl

    @triton.jit
    def _dequant_plane(
        packed_ptr, scales_ptr, zeros_ptr, rung_ptr, out_ptr,
        plane, O, I, G, group,
        s_pk_n, s_sc_n, s_zr_n, s_out_n,
        ACC: tl.constexpr, BLOCK_O: tl.constexpr, BLOCK_I: tl.constexpr,
    ):
        n = tl.program_id(0)
        o = tl.program_id(1) * BLOCK_O + tl.arange(0, BLOCK_O)
        i = tl.program_id(2) * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = (o[:, None] < O) & (i[None, :] < I)
        rung = tl.load(rung_ptr + n)
        byte = tl.load(packed_ptr + n * s_pk_n + o[:, None] * (I // 4) + (i // 4)[None, :],
                       mask=mask, other=0).to(tl.int32)
        q = (byte >> ((i % 4) * 2)[None, :]) & 3
        grp = (i // group)[None, :]
        sc = tl.load(scales_ptr + n * s_sc_n + o[:, None] * G + grp, mask=mask, other=0.0).to(tl.float32)
        zr = tl.load(zeros_ptr + n * s_zr_n + o[:, None] * G + grp, mask=mask, other=0).to(tl.float32)
        w = sc * (q.to(tl.float32) - zr)
        w = tl.where(rung > plane, w, 0.0)
        out_off = n * s_out_n + o[:, None] * I + i[None, :]
        if ACC:
            w += tl.load(out_ptr + out_off, mask=mask, other=0.0)
        tl.store(out_ptr + out_off, w, mask=mask)

    return _dequant_plane, triton


def dequant_rows_prefix_triton(
    layout: PlaneRowLayout,
    rows_by_plane: list[torch.Tensor],
    rungs: torch.Tensor,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Same contract as dequant_rows_prefix; fp32 accumulation, one launch per plane and matrix."""
    kernel, triton = _build_kernel()
    n = rows_by_plane[0].shape[0]
    dev = rows_by_plane[0].device
    rungs = rungs.to(device=dev, dtype=torch.int32).contiguous()
    offs = layout.offsets
    outs: dict[str, torch.Tensor] = {}
    for name in ("gu", "dn"):
        o_f, i_f = layout.mats[name]
        g = layout.n_groups(name)
        out = torch.empty(n, o_f, i_f, dtype=torch.float32, device=dev)
        for p, rows in enumerate(rows_by_plane):
            po, ps = offs[f"{name}_packed"]
            so, ss = offs[f"{name}_scales"]
            zo, zs = offs[f"{name}_zeros"]
            packed = rows[:, po : po + ps]
            scales = rows[:, so : so + ss].view(torch.float16)
            zeros = rows[:, zo : zo + zs]
            grid = (n, triton.cdiv(o_f, 32), triton.cdiv(i_f, 128))
            kernel[grid](
                packed, scales, zeros, rungs, out, p, o_f, i_f, g, layout.group_size,
                rows.stride(0), rows.stride(0) // 2, rows.stride(0), o_f * i_f,
                ACC=p > 0, BLOCK_O=32, BLOCK_I=128,
            )
        outs[name] = out
    return outs["gu"].to(dtype), outs["dn"].to(dtype)
