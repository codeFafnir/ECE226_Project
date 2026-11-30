"""Gate: record the installed vLLM attention surface that kvmix_vllm/hook.py is written against."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import inspect
from pathlib import Path

import vllm

from kvmix_vllm.hook import ATTENTION_CLASS_PATHS

METADATA_CLASSES: tuple[tuple[str, str], ...] = (
    ("vllm.v1.attention.backends.triton_attn", "TritonAttentionMetadata"),
    ("vllm.v1.attention.backends.flash_attn", "FlashAttentionMetadata"),
)
BACKENDS: tuple[tuple[str, str], ...] = (
    ("vllm.v1.attention.backends.triton_attn", "TritonAttentionBackend"),
    ("vllm.v1.attention.backends.flash_attn", "FlashAttentionBackend"),
)
FUNCTIONS: tuple[tuple[str, str], ...] = (
    ("vllm.forward_context", "get_forward_context"),
    ("vllm.forward_context", "ForwardContext"),
    ("vllm.config.cache", "CacheDType"),
)


def _load(module: str, name: str) -> object:
    return getattr(importlib.import_module(module), name)


def section(title: str, module: str, name: str, render: str) -> str:
    """One dump section; an import or attribute failure is written into the dump, not hidden."""
    try:
        obj = _load(module, name)
        if render == "fields":
            body = "\n".join(f"{f.name}: {f.type}" for f in dataclasses.fields(obj))  # type: ignore[arg-type]
        elif render == "kv_shape":
            body = inspect.getsource(obj.get_kv_cache_shape)  # type: ignore[attr-defined]
        elif render == "forward":
            body = inspect.getsource(obj.forward)  # type: ignore[attr-defined]
        else:
            body = inspect.getsource(obj)  # type: ignore[arg-type]
    except (ImportError, AttributeError, TypeError, OSError) as e:
        body = f"UNAVAILABLE: {e!r}"
    return f"\n## {title}: {module}.{name}\n{body}\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    parts = [f"vllm {vllm.__version__}\n"]
    for module, name in ATTENTION_CLASS_PATHS:
        parts.append(section("Attention.forward", module, name, "forward"))
    for module, name in METADATA_CLASSES:
        parts.append(section("metadata fields", module, name, "fields"))
    for module, name in BACKENDS:
        parts.append(section("kv cache shape", module, name, "kv_shape"))
    for module, name in FUNCTIONS:
        parts.append(section("source", module, name, "source"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(parts))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
