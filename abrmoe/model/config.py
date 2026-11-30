"""Qwen3-MoE config used by the standalone forward (mirrors HF Qwen3MoeConfig fields)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    """Strict typed config; field names match HF Qwen3MoeConfig for weight loading."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    num_experts: int
    num_experts_per_tok: int
    norm_topk_prob: bool
    hidden_act: str
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    attention_bias: bool
    attention_dropout: float
    decoder_sparse_step: int
    mlp_only_layers: list[int]
    tie_word_embeddings: bool
    initializer_range: float

    model_config = {"frozen": True}


def qwen3_30b_a3b_config() -> ModelConfig:
    """Verified HF config for Qwen/Qwen3-30B-A3B (config.json)."""
    return ModelConfig(
        vocab_size=151936,
        hidden_size=2048,
        intermediate_size=6144,
        moe_intermediate_size=768,
        num_hidden_layers=48,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
        num_experts=128,
        num_experts_per_tok=8,
        norm_topk_prob=True,
        hidden_act="silu",
        max_position_embeddings=40960,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        attention_bias=False,
        attention_dropout=0.0,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        tie_word_embeddings=False,
        initializer_range=0.02,
    )


def tiny_test_config() -> ModelConfig:
    """Small random config for CPU parity tests (2 layers, 8 experts)."""
    return ModelConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        hidden_act="silu",
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10_000.0,
        attention_bias=False,
        attention_dropout=0.0,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        tie_word_embeddings=False,
        initializer_range=0.02,
    )


class RuntimeBudget(BaseModel):
    """VRAM budget for the joint expert+KV controller (bytes)."""

    expert_budget_bytes: int = Field(ge=0)
    kv_budget_bytes: int = Field(ge=0)
    hard_cap_bytes: int = Field(ge=0)
    host_pin_cap_bytes: int = Field(ge=0)


def config_from_hf_dict(d: dict[str, object]) -> ModelConfig:
    """Build ModelConfig from a HF config.json dict (fields are named identically)."""
    names = ModelConfig.model_fields.keys()
    missing = [n for n in names if n not in d]
    if missing:
        raise KeyError(f"HF config missing fields {missing}")
    return ModelConfig(**{n: d[n] for n in names})
