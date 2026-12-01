"""vLLM attention hook: after each attention call, tier the request's paged KV blocks in place.

Everything version-specific (class path, forward context, metadata field names, cache layout) lives
here and fails loudly; bench/hub/dump_vllm_api.py prints the installed surface to check against.
"""

from __future__ import annotations

import importlib
import json
import re
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from kvmix.engine import ReqState, apply_step, new_state, tier_counts
from kvmix.policy import KvMixConfig

ATTENTION_CLASS_PATHS: tuple[tuple[str, str], ...] = (
    ("vllm.attention.layer", "Attention"),
    ("vllm.model_executor.layers.attention", "Attention"),
    ("vllm.model_executor.layers.attention.attention", "Attention"),
)
MAX_TRACKED_STATES = 512  # (layer, request) states; about 0.5 MB each at 16k context
LAYER_RE = re.compile(r"layers\.(\d+)\.")


@dataclass
class Tracked:
    state: ReqState
    last_seq: int


def config_from_env(env: Mapping[str, str]) -> tuple[KvMixConfig, str, str] | None:
    """None when KVMIX_SELECTOR is unset (plugin inert); else (config, stats path, layer-control path).

    The layer-control file (empty path = disabled) holds the one layer index to act on, -1 for all;
    it lets one server run a per-layer sensitivity sweep.
    """
    if "KVMIX_SELECTOR" not in env:
        return None
    cfg = KvMixConfig(
        selector=env["KVMIX_SELECTOR"],  # type: ignore[arg-type]
        hi_bits=int(env["KVMIX_HI_BITS"]), lo_bits=int(env["KVMIX_LO_BITS"]),
        hi_frac=float(env["KVMIX_HI_FRAC"]), window=int(env["KVMIX_WINDOW"]),
        sink=int(env["KVMIX_SINK"]), block_size=int(env["KVMIX_BLOCK_SIZE"]),
        probe_frac=float(env["KVMIX_PROBE_FRAC"]), seed=int(env["KVMIX_SEED"]),
    )
    return cfg, env["KVMIX_STATS"], env["KVMIX_LAYER_CONTROL"]


def attention_class() -> type[nn.Module]:
    errors: list[str] = []
    for module, name in ATTENTION_CLASS_PATHS:
        try:
            return getattr(importlib.import_module(module), name)
        except (ImportError, AttributeError) as e:
            errors.append(f"{module}.{name}: {e!r}")
    raise ImportError("vLLM Attention class not found; tried " + "; ".join(errors))


def _field(obj: object, names: tuple[str, ...]) -> torch.Tensor:
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    raise AttributeError(f"{type(obj).__name__} has none of {names}; fields: {sorted(vars(obj))}")


def layer_index(layer_name: str) -> int:
    m = LAYER_RE.search(layer_name)
    if m is None:
        raise ValueError(f"cannot read layer index from {layer_name!r}")
    return int(m.group(1))


def active_layer(control_path: str) -> int:
    return -1 if control_path == "" else int(Path(control_path).read_text().strip())


def _kv_for_layer(layer: nn.Module, virtual_engine: int) -> torch.Tensor:
    kv = layer.kv_cache  # type: ignore[attr-defined]
    return kv[virtual_engine] if isinstance(kv, (list, tuple)) else kv


def engine_kv(kv: torch.Tensor, block_size: int) -> torch.Tensor:
    """View a cache as [2, num_blocks, block_size, heads, dim].

    vLLM 0.34 stores LBNHC: [num_blocks, heads, block_size, 2 * dim].
    """
    if kv.dim() == 5 and kv.shape[0] == 2 and kv.shape[2] == block_size:
        return kv
    if kv.dim() == 4 and kv.shape[2] == block_size and kv.shape[3] % 2 == 0:
        num_blocks, heads, _, twice = kv.shape
        return kv.view(num_blocks, heads, block_size, 2, twice // 2).permute(3, 0, 2, 1, 4)
    raise ValueError(
        f"unsupported kv_cache {tuple(kv.shape)}; need [2, NB, {block_size}, H, D] "
        f"or LBNHC [NB, H, {block_size}, 2D]"
    )


def _track(
    tracked: OrderedDict[tuple[str, int], Tracked], key: tuple[str, int], prior: int,
    max_blocks: int, bs: int, heads: int, device: torch.device,
) -> Tracked:
    if prior == 0 or key not in tracked:
        # prior > 0 and unseen: warmup or a request whose first forward had no metadata.
        # The prefix stays unquantized; later steps are tracked from here.
        tracked.pop(key, None)
        tracked[key] = Tracked(new_state(max_blocks, bs, heads, device), prior)
    elif tracked[key].last_seq != prior:
        raise RuntimeError(
            f"KVMix lost track of request {key}: {prior} tokens already cached but tracked "
            f"{tracked[key].last_seq} "
            "(preemption or eviction of tracked state; lower concurrency)"
        )
    tracked.move_to_end(key)
    while len(tracked) > MAX_TRACKED_STATES:
        tracked.popitem(last=False)
    return tracked[key]


def on_attention(
    layer: nn.Module, query: torch.Tensor, cfg: KvMixConfig, stats_path: str, control_path: str,
    tracked: OrderedDict[tuple[str, int], Tracked],
) -> None:
    from vllm.forward_context import get_forward_context

    ctx = get_forward_context()
    if ctx.attn_metadata is None:
        return  # profiling / warmup pass
    if not isinstance(ctx.attn_metadata, dict):
        raise TypeError(f"expected dict attn_metadata, got {type(ctx.attn_metadata).__name__}")
    meta = ctx.attn_metadata[layer.layer_name]  # type: ignore[attr-defined]
    raw = _kv_for_layer(layer, int(getattr(ctx, "virtual_engine", 0)))
    if raw.numel() == 0:
        return
    kv = engine_kv(raw, cfg.block_size)
    if not kv.is_floating_point() or kv.element_size() < 2:
        raise TypeError(f"KVMix needs an unquantized KV cache, got {kv.dtype}")
    heads, dim = kv.shape[3], kv.shape[4]
    q_all = query.reshape(query.shape[0], -1, dim)
    table = _field(meta, ("block_table", "block_table_tensor"))
    seq_lens = _field(meta, ("seq_lens",)).tolist()
    starts = _field(meta, ("query_start_loc",)).tolist()
    name = layer.layer_name  # type: ignore[attr-defined]
    salt = layer_index(name)
    if active_layer(control_path) not in (-1, salt):
        return
    scale = float(layer.impl.scale)  # type: ignore[attr-defined]
    for b, seq_len in enumerate(seq_lens):
        q = q_all[starts[b] : starts[b + 1]]
        if q.shape[0] == 0:
            continue
        blocks = table[b].long()
        t = _track(tracked, (name, int(blocks[0])), seq_len - q.shape[0], table.shape[1], cfg.block_size, heads, kv.device)
        apply_step(cfg, kv, blocks, seq_len, q, scale, salt, t.state)
        t.last_seq = seq_len
        if salt == 0 and seq_len % cfg.block_size == 0:
            new, hi, lo = tier_counts(t.state, seq_len // cfg.block_size)
            with Path(stats_path).open("a") as f:
                f.write(json.dumps({"key": int(blocks[0]), "seq_len": seq_len, "new": new, "hi": hi, "lo": lo}) + "\n")


def patch_attention(cfg: KvMixConfig, stats_path: str, control_path: str) -> None:
    cls = attention_class()
    original = cls.forward
    tracked: OrderedDict[tuple[str, int], Tracked] = OrderedDict()

    def forward(self: nn.Module, query: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        out = original(self, query, *args, **kwargs)
        on_attention(self, query, cfg, stats_path, control_path, tracked)
        return out

    cls.forward = forward  # type: ignore[method-assign]
