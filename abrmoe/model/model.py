"""Standalone Qwen3-MoE causal LM with pluggable ExpertBackend and KVBackend."""

from __future__ import annotations

import torch
import torch.nn as nn

from abrmoe.model.config import ModelConfig
from abrmoe.model.layers import (
    ContiguousBF16KV,
    DecoderLayer,
    NaiveExpertBackend,
    RMSNorm,
    RotaryEmbedding,
    build_causal_mask,
)
from abrmoe.model.protocols import ExpertBackend, KVBackend


@torch.no_grad()
def _normal_cpu_gen_(tensor: torch.Tensor, std: float, gen: torch.Generator) -> None:
    """Fill tensor from a CPU generator so weights match across devices."""
    tensor.copy_(torch.randn(tensor.shape, generator=gen) * std)


class Qwen3MoeLM(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        experts: ExpertBackend | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        if experts is None:
            experts = NaiveExpertBackend(config, config.num_hidden_layers)
        self.experts = experts
        self.layers = nn.ModuleList(
            DecoderLayer(config, i, experts) for i in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._device = device
        self._dtype = dtype
        self.to(device=device, dtype=dtype)

    def init_weights(self, seed: int) -> None:
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        std = self.config.initializer_range
        from abrmoe.model.layers import DenseExpertBank

        for module in self.modules():
            if isinstance(module, nn.Linear):
                _normal_cpu_gen_(module.weight, std, g)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                _normal_cpu_gen_(module.weight, std, g)
            elif isinstance(module, DenseExpertBank):
                _normal_cpu_gen_(module.gate_up_proj, std, g)
                _normal_cpu_gen_(module.down_proj, std, g)
            elif isinstance(module, nn.Parameter):
                pass
        # routers
        from abrmoe.model.layers import TopKRouter

        for module in self.modules():
            if isinstance(module, TopKRouter):
                _normal_cpu_gen_(module.weight, std, g)

    def forward(
        self,
        input_ids: torch.Tensor,
        kv: KVBackend,
        attention_mask_2d: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return logits [B, T, V]."""
        batch, q_len = input_ids.shape
        past = kv.seq_length()
        inputs_embeds = self.embed_tokens(input_ids)
        position_ids = torch.arange(
            past, past + q_len, device=input_ids.device
        ).unsqueeze(0).expand(batch, -1)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        kv_len = past + q_len
        causal = build_causal_mask(batch, q_len, kv_len, input_ids.device, inputs_embeds.dtype)
        if attention_mask_2d is not None:
            # attention_mask_2d: [B, kv_len] with 1=keep
            am = attention_mask_2d[:, None, None, :].to(causal.dtype)
            causal = causal + (1.0 - am) * torch.finfo(causal.dtype).min
        hidden = inputs_embeds
        for layer in self.layers:
            hidden, _ = layer(hidden, causal, position_embeddings, kv)
        hidden = self.norm(hidden)
        return self.lm_head(hidden)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        kv: KVBackend,
        max_new_tokens: int,
        temperature: float,
    ) -> torch.Tensor:
        kv.reset()
        cur = input_ids
        # prefill
        logits = self.forward(cur, kv, None)
        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :]
            if temperature <= 0.0:
                next_id = next_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = torch.softmax(next_logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            cur = torch.cat([cur, next_id], dim=1)
            logits = self.forward(next_id, kv, None)
        return cur


def make_default_kv(
    config: ModelConfig,
    max_batch: int,
    max_seq: int,
    device: torch.device,
    dtype: torch.dtype,
) -> ContiguousBF16KV:
    return ContiguousBF16KV(config, max_batch, max_seq, device, dtype)
