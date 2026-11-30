"""Routing helpers for the vLLM adapter (no vLLM imports so they are CPU-testable)."""

from __future__ import annotations

import re
from typing import Any

import torch

_LAYER_RE = re.compile(r"layers\.(\d+)\.")


def layer_index(prefix: str) -> int:
    m = _LAYER_RE.search(prefix)
    if m is None:
        raise ValueError(f"cannot parse decoder layer index from prefix {prefix!r}")
    return int(m.group(1))


def route_from_logits(
    router_logits: torch.Tensor, top_k: int, renormalize: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Qwen3-MoE routing: softmax over experts, top-k, optional renormalization."""
    probs = torch.softmax(router_logits.float(), dim=-1)
    w, ids = torch.topk(probs, top_k, dim=-1)
    if renormalize:
        w = w / w.sum(dim=-1, keepdim=True)
    return w, ids


def resolve_routing(
    num_experts: int,
    top_k: int,
    renormalize: bool,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (topk_weights, topk_ids) from whichever calling convention this vLLM uses.

    Older versions pass router_logits; newer ones pass already-routed topk_weights/topk_ids.
    """
    if "topk_ids" in kwargs and "topk_weights" in kwargs:
        return kwargs["topk_weights"], kwargs["topk_ids"]
    if "router_logits" in kwargs:
        return route_from_logits(kwargs["router_logits"], top_k, renormalize)
    tensors = [a for a in args if isinstance(a, torch.Tensor)]
    if tensors and tensors[0].is_floating_point() and tensors[0].shape[-1] == num_experts:
        return route_from_logits(tensors[0], top_k, renormalize)
    ids = [t for t in tensors if not t.is_floating_point()]
    weights = [t for t in tensors if t.is_floating_point()]
    if ids and weights:
        return weights[0], ids[0]
    raise TypeError(f"cannot resolve routing from args={[type(a) for a in args]} kwargs={list(kwargs)}")
