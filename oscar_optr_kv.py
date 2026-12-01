"""Training-free OSCAR + OptR KV-cache rotation and FP8 cache for Qwen3.5-4B."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    ALL_ATTENTION_FUNCTIONS,
    Qwen3_5Attention,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0


def walsh_hadamard_matrix(n: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Construct orthonormal Walsh-Hadamard matrix of power-of-2 order n."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of 2, got {n}")
    h = torch.tensor([[1.0]], dtype=dtype, device=device)
    size = 1
    while size < n:
        h = torch.cat(
            [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)],
            dim=0,
        )
        size *= 2
    return h / math.sqrt(n)


def sequency_hadamard_matrix(n: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Construct GSR (Grouped Sequency-arranged Rotation) Hadamard matrix sorted by zero-crossings."""
    h = walsh_hadamard_matrix(n, device=device, dtype=dtype)
    signs = h >= 0
    zero_crossings = (signs[:, 1:] != signs[:, :-1]).sum(dim=1)
    order = torch.argsort(zero_crossings, stable=True)
    return h[order]


def bit_reversal_perm(n: int) -> torch.Tensor:
    """Return bit-reversal permutation for power-of-2 length, or interleaved group permutation otherwise."""
    if n > 0 and (n & (n - 1)) == 0:
        bits = int(math.log2(n))
        idx = [int(f"{i:0{bits}b}"[::-1], 2) for i in range(n)]
        return torch.tensor(idx, dtype=torch.long)
    # Interleave high/low eigen-directions evenly across 64-dim blocks when n is multiple of 64 (e.g. 192).
    block = 64 if n % 64 == 0 else math.gcd(n, 64)
    n_blocks = n // block
    sub_perm = bit_reversal_perm(block)
    perm = []
    for b in range(n_blocks):
        for s in sub_perm.tolist():
            perm.append(s * n_blocks + b)
    return torch.tensor(perm, dtype=torch.long)


def _block_gsr_hadamard(dim: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Construct orthonormal block-diagonal GSR Hadamard matrix for any multiple of 64."""
    if dim > 0 and (dim & (dim - 1)) == 0:
        return sequency_hadamard_matrix(dim, device=device, dtype=dtype)
    blocks = []
    rem = dim
    while rem > 0:
        p = 1 << (rem.bit_length() - 1)
        blocks.append(sequency_hadamard_matrix(p, device=device, dtype=dtype))
        rem -= p
    return torch.block_diag(*blocks)


def build_oscar_rotation(
    cov: torch.Tensor,
    rope_dim: int = 64,
    rope_block_split: bool = True,
    use_gsr: bool = True,
    use_bit_reversal: bool = True,
    ridge_eps: float = 1e-6,
) -> torch.Tensor:
    """Compute OSCAR spectral covariance-aware orthogonal rotation matrix R (cols are rotated basis).

    Given covariance C = E[X^T X] in R^{d x d}, computes descending KLT eigenbasis U,
    interleaves variance modes with bit-reversal P_br, and mixes with GSR Hadamard H_gsr:
        R = U @ P_br @ H_gsr
    When rope_block_split=True and 0 < rope_dim < d, keeps [0:rope_dim] and [rope_dim:d]
    in separate orthogonal blocks so oscillating RoPE channels never mix with static DC channels.
    """
    cov64 = cov.to(dtype=torch.float64)
    cov64 = 0.5 * (cov64 + cov64.T)
    d = cov64.shape[0]

    def _subspace_rot(sub_cov: torch.Tensor) -> torch.Tensor:
        sd = sub_cov.shape[0]
        trace_scale = max(float(torch.trace(sub_cov).item()) / sd, 1e-12)
        reg = sub_cov + (ridge_eps * trace_scale) * torch.eye(sd, dtype=torch.float64, device=sub_cov.device)
        evals, evecs = torch.linalg.eigh(reg)
        desc = torch.argsort(evals, descending=True)
        u = evecs[:, desc]
        if use_bit_reversal:
            perm = bit_reversal_perm(sd).to(device=sub_cov.device)
            u = u[:, perm]
        if use_gsr:
            h = _block_gsr_hadamard(sd, device=sub_cov.device, dtype=torch.float64)
        else:
            blocks = []
            rem = sd
            while rem > 0:
                p = 1 << (rem.bit_length() - 1)
                blocks.append(walsh_hadamard_matrix(p, device=sub_cov.device, dtype=torch.float64))
                rem -= p
            h = torch.block_diag(*blocks)
        return u @ h

    if rope_block_split and 0 < rope_dim < d:
        r_rot = _subspace_rot(cov64[:rope_dim, :rope_dim])
        r_non = _subspace_rot(cov64[rope_dim:, rope_dim:])
        rot = torch.block_diag(r_rot, r_non)
    else:
        rot = _subspace_rot(cov64)

    ortho_err = (rot.T @ rot - torch.eye(d, dtype=torch.float64, device=rot.device)).abs().max().item()
    if ortho_err > 1e-5:
        raise RuntimeError(f"Non-orthogonal rotation matrix generated (max err={ortho_err:.2e})")
    return rot


def quantize_fp8_grouped(x: torch.Tensor, group_size: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor [..., D] into float8_e4m3fn with dynamic per-group absmax scales."""
    *prefix, d = x.shape
    if d % group_size != 0:
        raise ValueError(f"head_dim={d} must be divisible by group_size={group_size}")
    n_groups = d // group_size
    xg = x.view(*prefix, n_groups, group_size)
    amax = xg.abs().amax(dim=-1, keepdim=True).to(torch.float32)
    scale = (amax / FP8_MAX).clamp(min=1e-12)
    q = (xg.to(torch.float32) / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.view(*prefix, d), scale.to(torch.bfloat16)


def dequantize_fp8_grouped(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Dequantize float8_e4m3fn tensor [..., D] using per-group scales [..., n_groups, 1]."""
    *prefix, d = q.shape
    n_groups = scale.shape[-2]
    group_size = d // n_groups
    out = q.view(*prefix, n_groups, group_size).to(dtype) * scale.to(dtype)
    return out.view(*prefix, d)


class FP8DynamicLayer(DynamicLayer):
    """Dynamic KV cache layer storing float8_e4m3fn keys/values and per-group bfloat16 scales."""

    def __init__(self, group_size: int = 256):
        super().__init__()
        self.group_size = group_size
        self.k_scales: torch.Tensor | None = None
        self.v_scales: torch.Tensor | None = None
        self.out_dtype: torch.dtype = torch.bfloat16

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.out_dtype = key_states.dtype
        self.dtype = torch.float8_e4m3fn
        self.device = key_states.device
        self.keys = torch.empty((0,), dtype=torch.float8_e4m3fn, device=self.device)
        self.values = torch.empty((0,), dtype=torch.float8_e4m3fn, device=self.device)
        self.k_scales = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
        self.v_scales = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
        self.is_initialized = True

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        kq, ks = quantize_fp8_grouped(key_states, self.group_size)
        vq, vs = quantize_fp8_grouped(value_states, self.group_size)

        if self.keys.numel() == 0:
            self.keys, self.values = kq, vq
            self.k_scales, self.v_scales = ks, vs
        else:
            self.keys = torch.cat([self.keys, kq], dim=-2)
            self.values = torch.cat([self.values, vq], dim=-2)
            self.k_scales = torch.cat([self.k_scales, ks], dim=-3)
            self.v_scales = torch.cat([self.v_scales, vs], dim=-3)

        k_deq = dequantize_fp8_grouped(self.keys, self.k_scales, dtype=self.out_dtype)
        v_deq = dequantize_fp8_grouped(self.values, self.v_scales, dtype=self.out_dtype)
        return k_deq, v_deq

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = self.get_seq_length() - abs(max_length)
        if self.get_seq_length() <= max_length:
            return
        self.keys = self.keys[..., :max_length, :]
        self.values = self.values[..., :max_length, :]
        self.k_scales = self.k_scales[..., :max_length, :, :]
        self.v_scales = self.v_scales[..., :max_length, :, :]

    def batch_repeat_interleave(self, repeats: int) -> None:
        if self.get_seq_length() > 0:
            self.keys = self.keys.repeat_interleave(repeats, dim=0)
            self.values = self.values.repeat_interleave(repeats, dim=0)
            self.k_scales = self.k_scales.repeat_interleave(repeats, dim=0)
            self.v_scales = self.v_scales.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self.get_seq_length() > 0:
            self.keys = self.keys[indices, ...]
            self.values = self.values[indices, ...]
            self.k_scales = self.k_scales[indices, ...]
            self.v_scales = self.v_scales[indices, ...]

    def cache_bytes(self) -> int:
        if not self.is_initialized or self.keys.numel() == 0:
            return 0
        return (
            self.keys.numel() * self.keys.element_size()
            + self.values.numel() * self.values.element_size()
            + self.k_scales.numel() * self.k_scales.element_size()
            + self.v_scales.numel() * self.v_scales.element_size()
        )


class FP8DynamicCache(DynamicCache):
    """DynamicCache replacing full-attention DynamicLayers with FP8DynamicLayer."""

    def __init__(self, config: Any, group_size: int = 256):
        super().__init__(config=config)
        self.group_size = group_size
        for idx, layer in enumerate(self.layers):
            if type(layer) is DynamicLayer:
                self.layers[idx] = FP8DynamicLayer(group_size=group_size)

    def kv_cache_bytes(self) -> int:
        total = 0
        for layer in self.layers:
            if isinstance(layer, FP8DynamicLayer):
                total += layer.cache_bytes()
            elif isinstance(layer, DynamicLayer) and layer.is_initialized and layer.keys.numel() > 0:
                total += (
                    layer.keys.numel() * layer.keys.element_size()
                    + layer.values.numel() * layer.values.element_size()
                )
        return total


def bf16_kv_cache_bytes(cache: DynamicCache) -> int:
    """Measure total KV bytes stored in a standard BF16 DynamicCache."""
    total = 0
    for layer in cache.layers:
        if isinstance(layer, DynamicLayer) and layer.is_initialized and layer.keys.numel() > 0:
            total += (
                layer.keys.numel() * layer.keys.element_size()
                + layer.values.numel() * layer.values.element_size()
            )
    return total


@dataclass
class LayerRotationParams:
    """Per-layer training-free OSCAR + OptR parameters for one full-attention layer."""

    layer_idx: int
    mu_k: torch.Tensor  # [H_kv, D] OptR attention-equivalent key offset
    r_k: torch.Tensor   # [H_kv, D, D] orthogonal key/query rotation
    r_v: torch.Tensor   # [H_kv, D, D] orthogonal value rotation


class _LayerStats:
    """Running second-moment accumulators for one full-attention layer."""

    def __init__(self, n_kv_heads: int, head_dim: int, device: torch.device):
        self.sum_k = torch.zeros((n_kv_heads, head_dim), dtype=torch.float64, device=device)
        self.tok_count = 0
        self.cov_k = torch.zeros((n_kv_heads, head_dim, head_dim), dtype=torch.float64, device=device)
        self.cov_v = torch.zeros((n_kv_heads, head_dim, head_dim), dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(
        self,
        q: torch.Tensor,  # [B, H_q, S, D]
        k: torch.Tensor,  # [B, H_kv, S, D]
        v: torch.Tensor,  # [B, H_kv, S, D]
        scaling: float,
        attn_mask: torch.Tensor | None = None,
    ) -> None:
        bsz, h_kv, seq_len, d = k.shape
        gqa = q.shape[1] // h_kv
        q32 = q.to(torch.float32)
        k32 = k.to(torch.float32)
        v32 = v.to(torch.float32)

        self.sum_k += k32.sum(dim=(0, 2)).to(torch.float64)
        self.tok_count += bsz * seq_len

        # Group query heads by KV head: [B, H_kv, gqa, S, D]
        qg = q32.view(bsz, h_kv, gqa, seq_len, d)
        # C_K[h] += sum_{b,g,s} q^T q
        qg_flat = qg.permute(1, 0, 2, 3, 4).reshape(h_kv, -1, d).to(torch.float64)
        self.cov_k += torch.bmm(qg_flat.transpose(1, 2), qg_flat)

        # Causal attention scores -> score-weighted value output second moment C_V = sum (P V)^T (P V)
        # Compute per batch & head to bound peak memory even on long sequences.
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=q.device), diagonal=1
        )
        for b in range(bsz):
            valid_q = None
            if attn_mask is not None and attn_mask.ndim == 2:
                valid_q = attn_mask[b].bool()
            for h in range(h_kv):
                qh = qg[b, h]         # [gqa, S, D]
                kh = k32[b, h]        # [S, D]
                vh = v32[b, h]        # [S, D]
                logits = torch.matmul(qh, kh.T) * scaling  # [gqa, S, S]
                logits = logits.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
                if valid_q is not None:
                    # Mask padding key positions so pad tokens don't distort softmax
                    logits = logits.masked_fill(~valid_q[None, None, :], float("-inf"))
                probs = F.softmax(logits, dim=-1, dtype=torch.float32)
                if valid_q is not None:
                    probs = probs * valid_q[None, :, None].to(torch.float32)
                out_h = torch.matmul(probs, vh)  # [gqa, S, D]
                out_flat = out_h.reshape(-1, d).to(torch.float64)
                self.cov_v[h] += out_flat.T @ out_flat


def _get_text_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise AttributeError("Cannot locate decoder layers on model")


@torch.no_grad()
def calibrate_oscar_optr(
    model: nn.Module,
    tokenized_batches: list[dict[str, torch.Tensor]],
    rope_dim: int = 64,
    rope_block_split: bool = True,
    use_gsr: bool = True,
    use_bit_reversal: bool = True,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[dict[int, LayerRotationParams], dict[str, Any]]:
    """Run training-free OSCAR + analytic OptR calibration on full-attention layers."""
    model.eval()
    device = next(model.parameters()).device
    layers = _get_text_layers(model)

    stats: dict[int, _LayerStats] = {}
    orig_forwards: dict[int, Callable[..., Any]] = {}

    for layer in layers:
        if getattr(layer, "layer_type", None) != "full_attention":
            continue
        attn: Qwen3_5Attention = layer.self_attn
        lidx = attn.layer_idx
        n_kv = attn.config.num_key_value_heads
        stats[lidx] = _LayerStats(n_kv, attn.head_dim, device=device)
        orig_forwards[lidx] = attn.forward

        def make_hook(mod: Qwen3_5Attention, orig_fn: Callable[..., Any], st: _LayerStats):
            def hooked_forward(
                hidden_states: torch.Tensor,
                position_embeddings: tuple[torch.Tensor, torch.Tensor],
                attention_mask: torch.Tensor | None,
                past_key_values: Any = None,
                **kwargs: Any,
            ):
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, mod.head_dim)
                q_states, _ = torch.chunk(
                    mod.q_proj(hidden_states).view(*input_shape, -1, mod.head_dim * 2), 2, dim=-1
                )
                q_states = mod.q_norm(q_states.view(hidden_shape)).transpose(1, 2)
                k_states = mod.k_norm(mod.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                v_states = mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                cos, sin = position_embeddings
                q_states, k_states = apply_rotary_pos_emb(q_states, k_states, cos, sin)
                st.update(q_states, k_states, v_states, mod.scaling, attn_mask=kwargs.get("raw_attention_mask"))
                return orig_fn(hidden_states, position_embeddings, attention_mask, past_key_values=past_key_values, **kwargs)

            return hooked_forward

        attn.forward = make_hook(attn, orig_forwards[lidx], stats[lidx])

    total_tokens = 0
    try:
        for batch in tokenized_batches:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
                total_tokens += int(attention_mask.sum().item())
            else:
                total_tokens += int(input_ids.numel())
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for layer in layers:
            if getattr(layer, "layer_type", None) == "full_attention":
                lidx = layer.self_attn.layer_idx
                layer.self_attn.forward = orig_forwards[lidx]

    rotations: dict[int, LayerRotationParams] = {}
    max_mu_norm = 0.0
    for lidx, st in sorted(stats.items()):
        mu_k = (st.sum_k / max(st.tok_count, 1)).to(dtype=dtype)
        max_mu_norm = max(max_mu_norm, float(mu_k.float().norm(dim=-1).max().item()))
        r_k_list, r_v_list = [], []
        for h in range(st.cov_k.shape[0]):
            r_k_list.append(
                build_oscar_rotation(
                    st.cov_k[h],
                    rope_dim=rope_dim,
                    rope_block_split=rope_block_split,
                    use_gsr=use_gsr,
                    use_bit_reversal=use_bit_reversal,
                ).to(dtype=dtype)
            )
            r_v_list.append(
                build_oscar_rotation(
                    st.cov_v[h],
                    rope_dim=rope_dim,
                    rope_block_split=False,  # Values have no RoPE
                    use_gsr=use_gsr,
                    use_bit_reversal=use_bit_reversal,
                ).to(dtype=dtype)
            )
        rotations[lidx] = LayerRotationParams(
            layer_idx=lidx,
            mu_k=mu_k,
            r_k=torch.stack(r_k_list, dim=0),
            r_v=torch.stack(r_v_list, dim=0),
        )

    meta = {
        "calibration_tokens": total_tokens,
        "num_full_attention_layers": len(rotations),
        "max_mu_k_l2": max_mu_norm,
        "rope_dim": rope_dim,
        "rope_block_split": rope_block_split,
        "use_gsr": use_gsr,
        "use_bit_reversal": use_bit_reversal,
    }
    return rotations, meta


def patch_qwen3_5_rotations(model: nn.Module, rotations: dict[int, LayerRotationParams]) -> dict[int, Callable[..., Any]]:
    """Patch Qwen3_5Attention layers with OSCAR+OptR pre-cache rotations and post-attn inverse value rotation."""
    layers = _get_text_layers(model)
    originals: dict[int, Callable[..., Any]] = {}

    for layer in layers:
        if getattr(layer, "layer_type", None) != "full_attention":
            continue
        attn: Qwen3_5Attention = layer.self_attn
        lidx = attn.layer_idx
        params = rotations[lidx]
        originals[lidx] = attn.forward

        def make_rotated_forward(mod: Qwen3_5Attention, rot: LayerRotationParams):
            mu_k = rot.mu_k.to(device=mod.k_proj.weight.device, dtype=mod.k_proj.weight.dtype)
            r_k = rot.r_k.to(device=mod.k_proj.weight.device, dtype=mod.k_proj.weight.dtype)
            r_v = rot.r_v.to(device=mod.v_proj.weight.device, dtype=mod.v_proj.weight.dtype)
            r_v_t = r_v.transpose(-1, -2).contiguous()
            h_kv = r_k.shape[0]
            gqa = mod.num_key_value_groups

            def rotated_forward(
                hidden_states: torch.Tensor,
                position_embeddings: tuple[torch.Tensor, torch.Tensor],
                attention_mask: torch.Tensor | None,
                past_key_values: Any = None,
                **kwargs: Any,
            ) -> tuple[torch.Tensor, torch.Tensor | None]:
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, mod.head_dim)

                query_states, gate = torch.chunk(
                    mod.q_proj(hidden_states).view(*input_shape, -1, mod.head_dim * 2), 2, dim=-1
                )
                gate = gate.reshape(*input_shape, -1)

                query_states = mod.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
                key_states = mod.k_norm(mod.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                value_states = mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                cos, sin = position_embeddings
                query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

                # OptR attention-equivalent key reparameterization (post-RoPE, softmax-invariant)
                key_states = key_states - mu_k[None, :, None, :]

                # OSCAR per-KV-head orthogonal rotations: Q' = Q R_K, K' = (K - mu) R_K, V' = V R_V
                bsz, _, q_len, d = query_states.shape
                q_grouped = query_states.view(bsz, h_kv, gqa, q_len, d)
                query_states = torch.einsum("bhgsd,hde->bhgse", q_grouped, r_k).reshape(bsz, h_kv * gqa, q_len, d)
                key_states = torch.einsum("bhsd,hde->bhse", key_states, r_k)
                value_states = torch.einsum("bhsd,hde->bhse", value_states, r_v)

                if past_key_values is not None:
                    key_states, value_states = past_key_values.update(key_states, value_states, mod.layer_idx)

                attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
                    mod.config._attn_implementation, eager_attention_forward
                )
                attn_output, attn_weights = attention_interface(
                    mod,
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    dropout=0.0 if not mod.training else mod.attention_dropout,
                    scaling=mod.scaling,
                    **kwargs,
                )

                # attn_output shape from HF attention interface: [B, S, H_q, D]
                # Undo R_V BEFORE elementwise sigmoid(gate) and o_proj!
                attn_grouped = attn_output.view(bsz, q_len, h_kv, gqa, d)
                attn_output = torch.einsum("bshgd,hde->bshge", attn_grouped, r_v_t)

                attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                attn_output = attn_output * torch.sigmoid(gate)
                attn_output = mod.o_proj(attn_output)
                return attn_output, attn_weights

            return rotated_forward

        attn.forward = make_rotated_forward(attn, params)

    return originals


def unpatch_qwen3_5_rotations(model: nn.Module, originals: dict[int, Callable[..., Any]]) -> None:
    """Restore original Qwen3_5Attention forward methods."""
    layers = _get_text_layers(model)
    for layer in layers:
        if getattr(layer, "layer_type", None) == "full_attention":
            lidx = layer.self_attn.layer_idx
            if lidx in originals:
                layer.self_attn.forward = originals[lidx]
