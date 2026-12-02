"""Move fused expert weights to pinned CPU RAM after vLLM loads the BF16 checkpoint.

Inert unless ABR_EXPERT_SLOTS is set. Attention, embeddings, norms, and the router
stay where vLLM put them. A pull copies one expert's gate, up, and down together.
"""

from __future__ import annotations

import faulthandler
import os
import traceback
from pathlib import Path
from typing import Any

import torch

from abrmoe.store.expert_cache import ExpertCache

SLOTS_ENV = "ABR_EXPERT_SLOTS"
STATS_ENV = "ABR_EXPERT_STATS"
_LAYERS: list[Any] = []
_CACHE: ExpertCache | None = None
_PACK: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
_INSTALLED = False


def split_w13(w13: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mid = w13.shape[1] // 2
    return w13[:, :mid, :], w13[:, mid:, :]


def register() -> None:
    global _INSTALLED
    raw = os.environ.get(SLOTS_ENV)
    if _INSTALLED or raw is None or raw == "":
        return
    slots = int(raw)
    faulthandler.enable(open("/tmp/expert_fault.txt", "w"))
    from vllm.model_executor.layers.fused_moe.layer import RoutedExperts
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )

    orig_init = RoutedExperts.__init__

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        _LAYERS.append(self)

    def apply(
        self: Any,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        del self, shared_experts, shared_experts_input
        return _run(slots, layer, x, topk_ids, topk_weights)

    def apply_monolithic(
        self: Any,
        layer: torch.nn.Module,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del self, input_ids
        ids, weights = _route(layer, router_logits)
        return _run(slots, layer, x, ids, weights)

    orig_process = UnquantizedFusedMoEMethod.process_weights_after_loading
    done: set[int] = set()

    def process(self: Any, layer: torch.nn.Module) -> None:
        idx = _LAYERS.index(layer)
        if idx in done:
            return
        device = layer.w13_weight.device
        dtype = layer.w13_weight.dtype
        orig_process(self, layer)
        _stash(idx, layer)
        done.add(idx)
        if len(done) == len(_LAYERS):
            _cache(slots, os.environ.get(STATS_ENV, "expert_stats.json"), device, dtype)

    RoutedExperts.__init__ = init  # type: ignore[method-assign]
    UnquantizedFusedMoEMethod.apply = apply  # type: ignore[method-assign]
    UnquantizedFusedMoEMethod.apply_monolithic = apply_monolithic  # type: ignore[method-assign]
    UnquantizedFusedMoEMethod.process_weights_after_loading = process  # type: ignore[method-assign]
    _INSTALLED = True


def _route(layer: Any, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if layer.scoring_func != "softmax":
        raise RuntimeError(f"expert cache only routes softmax, got {layer.scoring_func}")
    scores = torch.softmax(router_logits, dim=-1, dtype=torch.float32)
    weights, ids = torch.topk(scores, int(layer.top_k), dim=-1)
    if layer.renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    weights = weights * float(layer.routed_scaling_factor)
    return ids.to(torch.int64), weights.to(dtype=router_logits.dtype)


def _crash(note: str) -> None:
    text = note + "\n" + traceback.format_exc()
    print(text, flush=True)
    Path(os.environ.get(STATS_ENV, "expert_crash.txt") + ".crash").write_text(text)


def _run(
    slots: int,
    layer: torch.nn.Module,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    try:
        flat = x.reshape(-1, x.shape[-1])
        ids = topk_ids.reshape(flat.shape[0], -1)
        if ids.shape[0] != flat.shape[0]:
            raise RuntimeError(f"routing rows {tuple(ids.shape)} != tokens {tuple(flat.shape)}")
        weight = topk_weights.reshape(flat.shape[0], -1).to(dtype=flat.dtype)
        cache = _cache(slots, os.environ.get(STATS_ENV, "expert_stats.json"), flat.device, flat.dtype)
        out = cache.apply(_LAYERS.index(layer), flat, ids, weight)
        if layer is _LAYERS[-1]:
            cache.end_step()
            if flat.device.type != "cuda" or not torch.cuda.is_current_stream_capturing():
                cache.dump()
        return out.reshape(x.shape)
    except Exception:
        _crash(f"x {tuple(x.shape)} ids {tuple(topk_ids.shape)} weight {tuple(topk_weights.shape)}")
        raise


def _cache(slots: int, stats_path: str, device: torch.device, dtype: torch.dtype) -> ExpertCache:
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    if not _LAYERS:
        raise RuntimeError("ABR expert cache saw no RoutedExperts layers")
    try:
        gate, up, down = _PACK if _PACK is not None else _offload(device, dtype)
        free, total = torch.cuda.mem_get_info(device) if device.type == "cuda" else (0, 0)
        print(
            f"expert cache: {len(_LAYERS)} layers, {gate.shape[1]} experts, {slots} slots, free {free} / {total}",
            flush=True,
        )
        _CACHE = ExpertCache(gate, up, down, slots, device, stats_path)
        print("expert cache slots ready", flush=True)
    except Exception:
        _crash("offload")
        raise
    return _CACHE


def _stash(idx: int, layer: torch.nn.Module) -> None:
    global _PACK
    w13 = layer.w13_weight.data
    w2 = layer.w2_weight.data
    if _PACK is None:
        n_experts, fused, hidden = w13.shape
        inter = fused // 2
        _PACK = (
            torch.empty((len(_LAYERS), n_experts, inter, hidden), dtype=w13.dtype, pin_memory=True),
            torch.empty((len(_LAYERS), n_experts, inter, hidden), dtype=w13.dtype, pin_memory=True),
            torch.empty((len(_LAYERS), n_experts, hidden, inter), dtype=w2.dtype, pin_memory=True),
        )
    gate, up, down = _PACK
    inter = gate.shape[2]
    gate[idx].copy_(w13[:, :inter, :])
    up[idx].copy_(w13[:, inter:, :])
    down[idx].copy_(w2)
    device = w13.device
    dtype = w13.dtype
    layer.w13_weight = torch.nn.Parameter(torch.empty(0, device=device, dtype=dtype), requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(torch.empty(0, device=device, dtype=dtype), requires_grad=False)
    del w13, w2
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _offload(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sample = _LAYERS[0].w13_weight.data
    n_experts, fused, hidden = sample.shape
    inter = fused // 2
    n_layers = len(_LAYERS)
    gate = torch.empty((n_layers, n_experts, inter, hidden), dtype=sample.dtype, pin_memory=True)
    up = torch.empty_like(gate)
    down = torch.empty((n_layers, n_experts, hidden, inter), dtype=sample.dtype, pin_memory=True)
    for i, layer in enumerate(_LAYERS):
        w13 = layer.w13_weight.data
        w2 = layer.w2_weight.data
        gate[i].copy_(w13[:, :inter, :])
        up[i].copy_(w13[:, inter:, :])
        down[i].copy_(w2)
        layer.w13_weight = torch.nn.Parameter(torch.empty(0, device=device, dtype=dtype), requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(torch.empty(0, device=device, dtype=dtype), requires_grad=False)
        del w13, w2
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return gate, up, down
