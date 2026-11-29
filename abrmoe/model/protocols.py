"""Pluggable ExpertBackend and KVBackend protocols (Phase 1)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class ExpertBackend(Protocol):
    """Compute routed experts for one MoE layer.

    Contract mirrors HF Qwen3MoeExperts.forward:
    hidden [T, H], top_k_index [T, K], top_k_weights [T, K] -> [T, H].
    """

    def forward(
        self,
        layer_id: int,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor: ...


@runtime_checkable
class KVBackend(Protocol):
    """Per-layer KV cache with optional attention-score emission."""

    def update(
        self,
        layer_id: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append K/V for this layer; return full K/V used by attention."""
        ...

    def attention(
        self,
        layer_id: int,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        scaling: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return (attn_output [B,H,T,D], optional page attention mass)."""
        ...

    def seq_length(self) -> int: ...

    def reset(self) -> None: ...
