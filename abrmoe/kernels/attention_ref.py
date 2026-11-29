"""Reference mixed-precision paged attention with score emission."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from abrmoe.model.layers import repeat_kv


def paged_decode_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float,
    attention_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eager attention; returns (output [B,T,H,D] after transpose layout match, mass [B,Tk])."""
    n_rep = query.shape[1] // key.shape[1]
    key_states = repeat_kv(key, n_rep)
    value_states = repeat_kv(value, n_rep)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    mass = attn_weights.float().sum(dim=(1, 2))
    return attn_output, mass


def snapkv_window_importance(
    query_window: torch.Tensor,
    key: torch.Tensor,
    scaling: float,
    pool_kernel: int,
) -> torch.Tensor:
    """SnapKV-style: last window queries vs all keys; max-pool over query window.

    query_window: [B, H, W, D], key: [B, H_kv, Tk, D]
    returns importance [B, Tk]
    """
    n_rep = query_window.shape[1] // key.shape[1]
    key_states = repeat_kv(key, n_rep)
    scores = torch.matmul(query_window, key_states.transpose(2, 3)) * scaling
    # max over window then sum heads
    if pool_kernel > 1:
        # pool over query dim
        scores = F.max_pool1d(
            scores.flatten(0, 1), kernel_size=pool_kernel, stride=1, padding=pool_kernel // 2
        )
        # restore roughly
        b, h, w, tk = query_window.shape[0], query_window.shape[1], query_window.shape[2], key.shape[2]
        scores = scores.view(b * h, w, -1)
        if scores.shape[-1] != tk:
            scores = scores[..., :tk]
        scores = scores.view(b, h, w, tk)
    imp = scores.float().amax(dim=2).sum(dim=1)
    return imp
