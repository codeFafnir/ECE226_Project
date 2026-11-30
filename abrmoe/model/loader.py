"""Layer-wise safetensors loader for HF Qwen3-MoE checkpoints (per-expert tensor names).

Layer-wise because BF16 Qwen3-30B-A3B (~61 GB) does not fit a 48 GB GPU.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open

from abrmoe.model.config import ModelConfig
from abrmoe.model.layers import DecoderLayer, NaiveExpertBackend, RMSNorm


@dataclass
class CheckpointReader:
    model_dir: Path
    weight_map: dict[str, str]
    _handles: dict[str, object] = field(default_factory=dict)

    @staticmethod
    def open(model_dir: Path) -> CheckpointReader:
        index = model_dir / "model.safetensors.index.json"
        if index.exists():
            weight_map: dict[str, str] = json.loads(index.read_text())["weight_map"]
        else:
            single = model_dir / "model.safetensors"
            with safe_open(str(single), framework="pt", device="cpu") as f:
                weight_map = {k: single.name for k in f.keys()}
        return CheckpointReader(model_dir=model_dir, weight_map=weight_map)

    def get(self, name: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if name not in self.weight_map:
            raise KeyError(f"tensor {name} not in checkpoint {self.model_dir}")
        fname = self.weight_map[name]
        if fname not in self._handles:
            self._handles[fname] = safe_open(str(self.model_dir / fname), framework="pt", device="cpu")
        handle = self._handles[fname]
        return handle.get_tensor(name).to(device=device, dtype=dtype)  # type: ignore[attr-defined]


class _SingleLayerExperts(nn.Module):
    """Adapts a 1-layer NaiveExpertBackend to any layer_id (layer-wise processing)."""

    def __init__(self, backend: NaiveExpertBackend) -> None:
        super().__init__()
        self.backend = backend

    def forward(
        self,
        layer_id: int,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        del layer_id
        return self.backend.forward(0, hidden_states, top_k_index, top_k_weights)


def load_decoder_layer(
    reader: CheckpointReader,
    cfg: ModelConfig,
    layer_idx: int,
    device: torch.device,
    dtype: torch.dtype,
) -> DecoderLayer:
    """Build one DecoderLayer (BF16 experts included) from checkpoint tensors."""
    experts = _SingleLayerExperts(NaiveExpertBackend(cfg, 1))
    layer = DecoderLayer(cfg, layer_idx, experts).to(device=device, dtype=dtype)
    p = f"model.layers.{layer_idx}"

    def get(name: str) -> torch.Tensor:
        return reader.get(f"{p}.{name}", device, dtype)

    with torch.no_grad():
        for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
            getattr(layer.self_attn, n).weight.copy_(get(f"self_attn.{n}.weight"))
        layer.self_attn.q_norm.weight.copy_(get("self_attn.q_norm.weight"))
        layer.self_attn.k_norm.weight.copy_(get("self_attn.k_norm.weight"))
        layer.input_layernorm.weight.copy_(get("input_layernorm.weight"))
        layer.post_attention_layernorm.weight.copy_(get("post_attention_layernorm.weight"))
        layer.mlp.gate.weight.copy_(get("mlp.gate.weight"))  # type: ignore[union-attr]
        bank = experts.backend.layers[0]
        for e in range(cfg.num_experts):
            gate = get(f"mlp.experts.{e}.gate_proj.weight")
            up = get(f"mlp.experts.{e}.up_proj.weight")
            bank.gate_up_proj[e].copy_(torch.cat([gate, up], dim=0))
            bank.down_proj[e].copy_(get(f"mlp.experts.{e}.down_proj.weight"))
    return layer


def load_embed(
    reader: CheckpointReader, cfg: ModelConfig, device: torch.device, dtype: torch.dtype
) -> nn.Embedding:
    emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size).to(device=device, dtype=dtype)
    with torch.no_grad():
        emb.weight.copy_(reader.get("model.embed_tokens.weight", device, dtype))
    return emb


def load_final(
    reader: CheckpointReader, cfg: ModelConfig, device: torch.device, dtype: torch.dtype
) -> tuple[RMSNorm, nn.Linear]:
    norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(device=device, dtype=dtype)
    head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False).to(device=device, dtype=dtype)
    with torch.no_grad():
        norm.weight.copy_(reader.get("model.norm.weight", device, dtype))
        head.weight.copy_(reader.get("lm_head.weight", device, dtype))
    return norm, head
