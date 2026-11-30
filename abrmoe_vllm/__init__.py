"""ABR-MoE vLLM plugin. `register` is the `vllm.general_plugins` entry point."""

from __future__ import annotations


def register() -> None:
    from abrmoe_vllm.plugin import register_plugin

    register_plugin()
