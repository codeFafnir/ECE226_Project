"""CPU/GPU reference nested-plane fused MoE (Triton path optional under abrmoe.kernels.triton_moe)."""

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
