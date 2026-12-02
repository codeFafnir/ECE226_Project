"""vLLM general plugin entry point; inert unless KVMIX_SELECTOR is set."""

from __future__ import annotations

import os

from kvmix_vllm.hook import config_from_env, patch_attention


def register() -> None:
    parsed = config_from_env(os.environ)
    if parsed is not None:
        patch_attention(*parsed)
    from abrmoe_vllm.bf16_hook import register as register_expert_cache

    register_expert_cache()
