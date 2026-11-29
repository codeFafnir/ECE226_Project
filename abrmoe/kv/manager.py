"""Mixed-precision KV page manager (Phase 7). CPU-faithful reference implementation."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from abrmoe.model.config import ModelConfig
from abrmoe.model.layers import repeat_kv
from abrmoe.policy.types import KvTier


def bytes_per_token(tier: KvTier, num_kv_heads: int, head_dim: int) -> int:
    """K+V bytes for one token at one layer."""
    elems = 2 * num_kv_heads * head_dim
    if tier == KvTier.BF16:
        return elems * 2
    if tier == KvTier.FP8:
        return elems * 1
    if tier == KvTier.INT4:
        return (elems + 1) // 2 + elems // 32 * 2  # packed + rough scale overhead
    if tier == KvTier.INT2:
        return (elems + 3) // 4 + elems // 32 * 2
    return 0


@dataclass
class PageMeta:
    page_id: int
    start_tok: int
    n_tok: int
    tier: KvTier
    importance: float
    pinned: bool


@dataclass
class MixedKVManager:
    """Paged mixed-precision KV; implements KVBackend protocol methods."""

    config: ModelConfig
    max_batch: int
    max_seq: int
    page_tokens: int
    sink_tokens: int
    recent_window: int
    gamma: float
    device: torch.device
    dtype: torch.dtype
    _len: int = 0
    pages: list[PageMeta] = field(default_factory=list)
    # store BF16 master copy for correctness; tiers are logical residency labels for budget
    k_master: torch.Tensor | None = None
    v_master: torch.Tensor | None = None
    # simulated quantized views (dequant on read for INT tiers)
    tier_of_token: list[KvTier] = field(default_factory=list)

    def __post_init__(self) -> None:
        shape = (
            self.config.num_hidden_layers,
            self.max_batch,
            self.config.num_key_value_heads,
            self.max_seq,
            self.config.head_dim,
        )
        self.k_master = torch.zeros(shape, device=self.device, dtype=self.dtype)
        self.v_master = torch.zeros(shape, device=self.device, dtype=self.dtype)
        self.pages = []
        self.tier_of_token = []
        self._len = 0

    def seq_length(self) -> int:
        return self._len

    def reset(self) -> None:
        self._len = 0
        self.pages = []
        self.tier_of_token = []

    def bytes_used(self) -> int:
        total = 0
        for t in range(self._len):
            tier = self.tier_of_token[t] if t < len(self.tier_of_token) else KvTier.BF16
            total += bytes_per_token(
                tier, self.config.num_key_value_heads, self.config.head_dim
            ) * self.config.num_hidden_layers
        return total

    def update(
        self,
        layer_id: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.k_master is not None and self.v_master is not None
        t_new = key_states.shape[2]
        start = self._len
        end = start + t_new
        if end > self.max_seq:
            raise RuntimeError(f"KV overflow: {end} > {self.max_seq}")
        self.k_master[layer_id, :, :, start:end, :] = key_states
        self.v_master[layer_id, :, :, start:end, :] = value_states
        if layer_id == self.config.num_hidden_layers - 1:
            for t in range(start, end):
                self.tier_of_token.append(KvTier.BF16)
            self._len = end
            self._rebuild_pages()
        return self.k_master[layer_id, :, :, :end, :], self.v_master[layer_id, :, :, :end, :]

    def _rebuild_pages(self) -> None:
        pages: list[PageMeta] = []
        for start in range(0, self._len, self.page_tokens):
            n = min(self.page_tokens, self._len - start)
            page_id = start // self.page_tokens
            # pin sinks + recent
            pinned = start < self.sink_tokens or start >= max(0, self._len - self.recent_window)
            # tier = min tier among tokens (most compressed wins for accounting)
            tiers = self.tier_of_token[start : start + n]
            tier = min(tiers, key=lambda x: list(KvTier).index(x)) if tiers else KvTier.BF16
            if pinned:
                tier = KvTier.BF16
            pages.append(
                PageMeta(
                    page_id=page_id,
                    start_tok=start,
                    n_tok=n,
                    tier=tier,
                    importance=0.0,
                    pinned=pinned,
                )
            )
        self.pages = pages

    def update_importance(self, page_mass: torch.Tensor) -> None:
        """page_mass [B, Tk]; aggregate to pages with EWMA."""
        mass = page_mass[0].detach().float().cpu()
        for p in self.pages:
            chunk = mass[p.start_tok : p.start_tok + p.n_tok].sum().item()
            p.importance = self.gamma * p.importance + chunk
        # refresh pins
        for p in self.pages:
            p.pinned = p.start_tok < self.sink_tokens or p.start_tok >= max(
                0, self._len - self.recent_window
            )
            if p.pinned:
                for t in range(p.start_tok, p.start_tok + p.n_tok):
                    self.tier_of_token[t] = KvTier.BF16
                p.tier = KvTier.BF16

    def retier(self, page_id: int, target: KvTier) -> None:
        p = self.pages[page_id]
        if p.pinned and target != KvTier.BF16:
            raise RuntimeError("cannot demote pinned page")
        for t in range(p.start_tok, p.start_tok + p.n_tok):
            self.tier_of_token[t] = target
        p.tier = target

    def evict(self, page_id: int) -> None:
        self.retier(page_id, KvTier.EVICTED)

    def _materialize_kv(
        self, layer_id: int, end: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return K, V and keep-mask over tokens (False = evicted)."""
        assert self.k_master is not None and self.v_master is not None
        k = self.k_master[layer_id, :, :, :end, :].clone()
        v = self.v_master[layer_id, :, :, :end, :].clone()
        keep = torch.ones(end, dtype=torch.bool, device=self.device)
        for t in range(end):
            tier = self.tier_of_token[t] if t < len(self.tier_of_token) else KvTier.BF16
            if tier == KvTier.EVICTED:
                keep[t] = False
                continue
            if tier == KvTier.BF16:
                continue
            # simulate quantization noise for non-BF16 tiers (CPU reference)
            k[:, :, t, :], v[:, :, t, :] = _fake_quant_kv(k[:, :, t, :], v[:, :, t, :], tier)
        return k, v, keep

    def attention(
        self,
        layer_id: int,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        scaling: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del key, value
        end = self._len
        k, v, keep = self._materialize_kv(layer_id, end)
        n_rep = query.shape[1] // k.shape[1]
        key_states = repeat_kv(k, n_rep)
        value_states = repeat_kv(v, n_rep)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        # mask evicted
        neg = torch.finfo(attn_weights.dtype).min
        evict_mask = (~keep).to(attn_weights.device)
        attn_weights = attn_weights.masked_fill(evict_mask[None, None, None, :], neg)
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        page_mass = attn_weights.float().sum(dim=(1, 2))
        self.update_importance(page_mass)
        return attn_output, page_mass


def _fake_quant_kv(
    k: torch.Tensor, v: torch.Tensor, tier: KvTier
) -> tuple[torch.Tensor, torch.Tensor]:
    """KIVI-style: per-channel K, per-token V asymmetric quant (reference)."""
    bits = {KvTier.FP8: 8, KvTier.INT4: 4, KvTier.INT2: 2}[tier]
    qmax = float((1 << (bits - 1)) - 1)

    # K: per-channel (last dim)
    k_max = k.abs().amax(dim=-2, keepdim=True).clamp(min=1e-8)
    k_scale = k_max / qmax
    k_q = torch.round(k / k_scale).clamp(-qmax, qmax)
    k_dq = k_q * k_scale

    # V: per-token (quantize over head_dim)
    v_max = v.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    v_scale = v_max / qmax
    v_q = torch.round(v / v_scale).clamp(-qmax, qmax)
    v_dq = v_q * v_scale
    return k_dq.to(k.dtype), v_dq.to(v.dtype)
