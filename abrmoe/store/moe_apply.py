"""One grouped SwiGLU for every selected expert. CUDA uses vLLM's fused kernel."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def torch_experts(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    ids: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    slots = ids.to(device=w13.device, dtype=torch.long)
    scale = weight.to(device=x.device, dtype=x.dtype)
    flat_slots = slots.reshape(-1)
    xs = x.reshape(-1, x.shape[-1]).repeat_interleave(slots.shape[1], dim=0).unsqueeze(-1)
    hid = torch.bmm(w13.index_select(0, flat_slots), xs).squeeze(-1)
    mid = w13.shape[1] // 2
    gate, up = hid[:, :mid], hid[:, mid:]
    y = torch.bmm(w2.index_select(0, flat_slots), (F.silu(gate) * up).unsqueeze(-1)).squeeze(-1)
    y = y * scale.reshape(-1, 1)
    return y.view(x.shape[0], slots.shape[1], x.shape[-1]).sum(dim=1)


def experts(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    ids: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    if x.device.type != "cuda":
        return torch_experts(x, w13, w2, ids, weight)
    from vllm.model_executor.layers.fused_moe import fused_experts

    return fused_experts(
        x.contiguous(),
        w13,
        w2,
        weight.to(dtype=x.dtype).contiguous(),
        ids.to(dtype=torch.int32).contiguous(),
    )
