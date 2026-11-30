"""Reference nested-plane MoE (CPU/GPU torch); fused dequant lives in abrmoe.kernels.dequant."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from abrmoe.quant.gptq import dequant_2bit


def nested_expert_mlp(
    hidden: torch.Tensor,
    gate_up_planes: list[torch.Tensor],
    down_planes: list[torch.Tensor],
    rung: int,
) -> torch.Tensor:
    """Accumulate dequantized planes then SwiGLU + down.

    gate_up_planes[p]: [2I, H] float
    down_planes[p]: [H, I] float
    """
    if rung <= 0:
        return torch.zeros_like(hidden)
    gu = gate_up_planes[0]
    dn = down_planes[0]
    for p in range(1, rung):
        gu = gu + gate_up_planes[p]
        dn = dn + down_planes[p]
    gate, up = F.linear(hidden, gu).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, dn)


def nested_moe_reference(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    expert_gate_up: list[list[list[torch.Tensor]]],
    expert_down: list[list[list[torch.Tensor]]],
    rungs: torch.Tensor,
) -> torch.Tensor:
    """expert_*[expert][plane] tensors; rungs [E]."""
    out = torch.zeros_like(hidden_states)
    t, _ = hidden_states.shape
    k = top_k_index.shape[1]
    for ti in range(t):
        acc = torch.zeros_like(hidden_states[ti])
        for ki in range(k):
            e = int(top_k_index[ti, ki].item())
            w = top_k_weights[ti, ki]
            r = int(rungs[e].item())
            if r <= 0:
                continue
            y = nested_expert_mlp(
                hidden_states[ti : ti + 1],
                expert_gate_up[e],
                expert_down[e],
                r,
            )[0]
            acc = acc + w * y
        out[ti] = acc
    return out


def planes_from_packed(
    packed_list: list[torch.Tensor],
    scales_list: list[torch.Tensor],
    zeros_list: list[torch.Tensor],
    group_size: int,
) -> list[torch.Tensor]:
    return [
        dequant_2bit(p, s, z, group_size) for p, s, z in zip(packed_list, scales_list, zeros_list)
    ]


def rotated_nested_moe_reference(
    z: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gu_deq: torch.Tensor,
    dn_deq: torch.Tensor,
    signs_h: torch.Tensor,
    signs_i: torch.Tensor,
    block_h: int,
    block_i: int,
) -> torch.Tensor:
    """Reference for plane-served experts: z [T,H], gu_deq [E,2I,H], dn_deq [E,H,I] in rotated bases.

    Matmuls run in the weights' dtype; entries of top_k_index equal to -1 are skipped.

    Gate/up input is rotated once (signs shared per layer); the SwiGLU output is rotated before
    the down projection, matching how the weights were quantized.
    """
    from abrmoe.quant.hadamard import apply_incoherence_activation

    xr = apply_incoherence_activation(z.float(), signs_h, block_h)
    out = torch.zeros(z.shape, dtype=torch.float32, device=z.device)
    wdt = gu_deq.dtype
    for e in torch.unique(top_k_index).tolist():
        if e < 0:  # -1 marks entries handled by another chunk
            continue
        tok, slot = torch.where(top_k_index == e)
        gate, up = F.linear(xr[tok].to(wdt), gu_deq[e]).chunk(2, dim=-1)
        act = apply_incoherence_activation((F.silu(gate) * up).float(), signs_i, block_i)
        y = F.linear(act.to(wdt), dn_deq[e]).float() * top_k_weights[tok, slot, None].float()
        out.index_add_(0, tok, y)
    return out.to(z.dtype)
