"""Layer-wise helpers: prefill attention/router passes and per-expert Hessian accumulation."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from abrmoe.model.config import ModelConfig
from abrmoe.model.layers import DecoderLayer, RotaryEmbedding, build_causal_mask, repeat_kv
from abrmoe.quant.hadamard import apply_incoherence_activation


class PrefillKV:
    """KVBackend for full-sequence passes without a cache (calibration / perplexity)."""

    def update(
        self, layer_id: int, key_states: torch.Tensor, value_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del layer_id
        return key_states, value_states

    def attention(
        self,
        layer_id: int,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        scaling: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del layer_id
        n_rep = query.shape[1] // key.shape[1]
        out = F.scaled_dot_product_attention(
            query, repeat_kv(key, n_rep), repeat_kv(value, n_rep),
            attn_mask=attention_mask, scale=scaling,
        )
        return out.transpose(1, 2).contiguous(), None

    def seq_length(self) -> int:
        return 0

    def reset(self) -> None:
        return None


class HessianAccum:
    """Per-expert X'^T X' accumulators in the rotated bases (gate/up input and down input)."""

    def __init__(self, cfg: ModelConfig, device: torch.device) -> None:
        e, h, i = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
        self.h_gu = torch.zeros(e, h, h, device=device)
        self.h_dn = torch.zeros(e, i, i, device=device)
        self.count = torch.zeros(e, dtype=torch.int64, device=device)

    def normalized(self, min_tokens: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(H_gu, H_dn, starved mask). Starved experts get identity (GPTQ degenerates to RTN)."""
        starved = self.count < min_tokens
        denom = self.count.clamp(min=1).float().view(-1, 1, 1)
        h_gu, h_dn = self.h_gu / denom, self.h_dn / denom
        for h in (h_gu, h_dn):
            n = h.shape[-1]
            eye = torch.eye(n, device=h.device).expand_as(h)
            h.copy_(torch.where(starved.view(-1, 1, 1), eye, h))
        return h_gu, h_dn, starved


def attention_block(
    layer: DecoderLayer,
    hidden: torch.Tensor,
    cos_sin: tuple[torch.Tensor, torch.Tensor],
    causal: torch.Tensor,
) -> torch.Tensor:
    """hidden + attn(norm(hidden)) for full-sequence input [B,T,H]."""
    attn_out, _ = layer.self_attn(
        layer.input_layernorm(hidden), cos_sin, causal, PrefillKV()
    )
    return hidden + attn_out


def route(layer: DecoderLayer, z_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(top_k_weights [T,K], top_k_index [T,K]) from the layer router."""
    _, weights, idx = layer.mlp.gate(z_flat)  # type: ignore[union-attr]
    return weights, idx


def accumulate_hessians(
    acc: HessianAccum,
    layer: DecoderLayer,
    z_flat: torch.Tensor,
    top_k_index: torch.Tensor,
    signs_h: torch.Tensor,
    signs_i: torch.Tensor,
    block_h: int,
    block_i: int,
) -> None:
    bank = layer.mlp.experts.backend.layers[0]  # type: ignore[union-attr,operator]
    for e in torch.unique(top_k_index).tolist():
        rows = (top_k_index == e).any(dim=1)
        x = z_flat[rows]
        xr = apply_incoherence_activation(x.float(), signs_h, block_h)
        gate, up = F.linear(x, bank.gate_up_proj[e]).chunk(2, dim=-1)
        ar = apply_incoherence_activation((F.silu(gate) * up).float(), signs_i, block_i)
        acc.h_gu[e] += xr.T @ xr
        acc.h_dn[e] += ar.T @ ar
        acc.count[e] += x.shape[0]


def sequence_chunks(n_seq: int, chunk: int) -> list[slice]:
    return [slice(i, min(i + chunk, n_seq)) for i in range(0, n_seq, chunk)]


def rope_and_mask(
    cfg: ModelConfig, rotary: RotaryEmbedding, hidden: torch.Tensor
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    b, t, _ = hidden.shape
    pos = torch.arange(t, device=hidden.device).unsqueeze(0).expand(b, -1)
    cos_sin = rotary(hidden, pos)
    causal = build_causal_mask(b, t, t, hidden.device, hidden.dtype)
    return cos_sin, causal
