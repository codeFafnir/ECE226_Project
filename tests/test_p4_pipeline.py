"""P4: GPTQ quality, row layout, checkpoint loader parity, and the tiny end-to-end quantize+ppl gate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from abrmoe.model.config import tiny_test_config
from abrmoe.model.layers import RotaryEmbedding
from abrmoe.model.loader import CheckpointReader, load_decoder_layer, load_embed, load_final
from abrmoe.quant.calibrate import attention_block, rope_and_mask, route
from abrmoe.quant.eval_ppl import perplexity_variants
from abrmoe.quant.expert_planes import build_batched_planes
from abrmoe.quant.gptq import dequant_2bit_batched, hqq_weight_2bit, dequant_2bit, quantize_weight_2bit
from abrmoe.quant.layout import PlaneRowLayout, pack_rows, unpack_rows
from abrmoe.quant.pipeline import moe_forward_bf16, quantize_model

CPU = torch.device("cpu")


def test_gptq_beats_rtn_on_correlated_hessian() -> None:
    torch.manual_seed(0)
    n, d, o = 8192, 256, 128
    mix = torch.randn(d, d) * (torch.rand(d) ** 3 * 3 + 0.05)
    x = torch.randn(n, d) @ mix
    h = x.T @ x / n
    w = torch.randn(o, d) * 0.05

    def err(dq: torch.Tensor) -> float:
        return ((x @ (w - dq).T).norm() / (x @ w.T).norm()).item()

    p, s, z = quantize_weight_2bit(w, h, 64, 1.0)
    gptq_err = err(dequant_2bit(p, s, z, 64))
    p2, s2, z2 = hqq_weight_2bit(w, 64)
    rtn_err = err(dequant_2bit(p2, s2, z2, 64))
    assert gptq_err < 0.9 * rtn_err


def test_batched_gptq_matches_single_and_planes_improve() -> None:
    torch.manual_seed(1)
    w = torch.randn(3, 16, 64) * 0.05
    x = torch.randn(3, 512, 64)
    h = x.transpose(1, 2) @ x / 512
    bp = build_batched_planes(w, h, 32)
    assert bool((bp.epsilon[:, 1] > bp.epsilon[:, 2]).all() and (bp.epsilon[:, 2] > bp.epsilon[:, 3]).all())
    p, s, z = quantize_weight_2bit(w[1], h[1], 32, 1.0)
    ref = dequant_2bit(p, s, z, 32)
    got = dequant_2bit_batched(*quantize_weight_2bit_batched_triplet(w[1:2], h[1:2]), 32)[0]
    assert torch.allclose(ref, got, atol=1e-5)


def quantize_weight_2bit_batched_triplet(w: torch.Tensor, h: torch.Tensor):  # type: ignore[no-untyped-def]
    from abrmoe.quant.gptq import quantize_weight_2bit_batched

    return quantize_weight_2bit_batched(w, h, 32, 1.0)


def test_layout_pack_unpack_roundtrip() -> None:
    lay = PlaneRowLayout(hidden=64, inter=32, group_size=32)
    torch.manual_seed(2)
    wg = torch.randn(2, 64, 64) * 0.05
    wd = torch.randn(2, 64, 32) * 0.05
    hg = torch.eye(64).expand(2, 64, 64).contiguous()
    hd = torch.eye(32).expand(2, 32, 32).contiguous()
    gu = build_batched_planes(wg, hg, 32).planes[0]
    dn = build_batched_planes(wd, hd, 32).planes[0]
    rows = pack_rows(lay, gu, dn)
    assert rows.shape == (2, lay.row_bytes) and lay.row_bytes % 16 == 0
    gu2, dn2 = unpack_rows(lay, rows)
    for a, b in ((gu, gu2), (dn, dn2)):
        assert a.packed.equal(b.packed) and a.zeros.equal(b.zeros) and a.scales.equal(b.scales)


def _write_hf_checkpoint(tmp: Path) -> tuple[Qwen3MoeForCausalLM, Path]:
    cfg = tiny_test_config()
    hc = Qwen3MoeConfig(
        vocab_size=cfg.vocab_size, hidden_size=cfg.hidden_size, intermediate_size=cfg.intermediate_size,
        moe_intermediate_size=cfg.moe_intermediate_size, num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads, num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim, num_experts=cfg.num_experts, num_experts_per_tok=cfg.num_experts_per_tok,
        norm_topk_prob=True, max_position_embeddings=256, rms_norm_eps=cfg.rms_norm_eps,
        rope_theta=cfg.rope_theta, tie_word_embeddings=False, decoder_sparse_step=1,
        mlp_only_layers=[], attn_implementation="eager",
    )
    torch.manual_seed(0)
    hf = Qwen3MoeForCausalLM(hc).eval()
    with torch.no_grad():  # HF default init is tiny; use a realistic scale for experts
        for layer in hf.model.layers:
            layer.mlp.experts.gate_up_proj.normal_(0.0, 0.05)
            layer.mlp.experts.down_proj.normal_(0.0, 0.05)
    out = tmp / "ckpt"
    hf.save_pretrained(out)
    (out / "config.json").write_text(json.dumps(cfg.model_dump()))
    return hf, out


def test_loader_matches_hf_logits(tmp_path: Path) -> None:
    hf, ckpt = _write_hf_checkpoint(tmp_path)
    cfg = tiny_test_config()
    reader = CheckpointReader.open(ckpt)
    ids = torch.randint(0, cfg.vocab_size, (2, 24))
    with torch.no_grad():
        h = load_embed(reader, cfg, CPU, torch.float32)(ids)
        rotary = RotaryEmbedding(cfg)
        for li in range(cfg.num_hidden_layers):
            layer = load_decoder_layer(reader, cfg, li, CPU, torch.float32)
            cos_sin, causal = rope_and_mask(cfg, rotary, h)
            a = attention_block(layer, h, cos_sin, causal)
            z = layer.post_attention_layernorm(a).reshape(-1, cfg.hidden_size)
            w, idx = route(layer, z)
            h = a + moe_forward_bf16(layer, z, w, idx).reshape_as(a)
        norm, head = load_final(reader, cfg, CPU, torch.float32)
        mine = head(norm(h))
        ref = hf(ids).logits
    assert (mine - ref).abs().max().item() < 1e-4


def test_tiny_quantize_and_ppl_gate(tmp_path: Path) -> None:
    _hf, ckpt = _write_hf_checkpoint(tmp_path)
    cfg = tiny_test_config()
    g = torch.Generator().manual_seed(0)
    calib = torch.randint(0, cfg.vocab_size, (64, 64), generator=g)
    bank_dir = tmp_path / "bank"
    quantize_model(
        ckpt, bank_dir, calib, group_size=32, input_block=32, seed=0, min_tokens=16,
        expert_chunk=4, seq_chunk=16, device=CPU, dtype=torch.float32,
    )
    eps = torch.load(bank_dir / "epsilon.pt")
    assert eps.shape == (cfg.num_hidden_layers, cfg.num_experts, 4)
    assert bool((eps[..., 1] > eps[..., 2]).all() and (eps[..., 2] > eps[..., 3]).all())
    assert float(eps[..., 3].mean()) < 0.02
    ev = torch.randint(0, cfg.vocab_size, (8, 32), generator=g)
    ppl = perplexity_variants(ckpt, bank_dir, ev, [0, 1, 2, 3], 4, CPU, torch.float32)
    d = {r: abs(ppl[r] - ppl[0]) for r in (1, 2, 3)}
    assert d[3] <= d[2] <= d[1] + 1e-9
    assert abs(ppl[3] / ppl[0] - 1.0) < 0.01

    # resume: second call skips every layer and leaves the bank untouched
    before = (bank_dir / "plane_0.bin").read_bytes()
    quantize_model(
        ckpt, bank_dir, calib, group_size=32, input_block=32, seed=0, min_tokens=16,
        expert_chunk=4, seq_chunk=16, device=CPU, dtype=torch.float32,
    )
    assert (bank_dir / "plane_0.bin").read_bytes() == before
    assert pytest is not None
