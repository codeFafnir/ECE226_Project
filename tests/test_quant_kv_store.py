"""Phases 4–7: quant, KV, store smoke tests."""

from __future__ import annotations

import torch

from abrmoe.kv.manager import MixedKVManager
from abrmoe.model.config import tiny_test_config
from abrmoe.quant.gptq import dequant_2bit, hqq_weight_2bit, pack_2bit, unpack_2bit
from abrmoe.quant.hadamard import fwht, is_power_of_two
from abrmoe.quant.planes import build_residual_planes, dequant_prefix
from abrmoe.store.plane_pools import MultiPlanePools
from abrmoe.policy.types import KvTier


def test_fwht_involutive() -> None:
    x = torch.randn(8, 16)
    y = fwht(fwht(x, 1), 1)
    assert torch.allclose(x, y, atol=1e-5)


def test_pack_unpack() -> None:
    q = torch.randint(0, 4, (3, 16), dtype=torch.int32)
    p = pack_2bit(q)
    assert unpack_2bit(p, 16).equal(q)


def test_hqq_roundtrip_err() -> None:
    w = torch.randn(32, 64)
    p, s, z = hqq_weight_2bit(w, 32)
    dq = dequant_2bit(p, s, z, 32)
    rel = torch.linalg.norm(w - dq) / torch.linalg.norm(w)
    assert rel < 0.5


def test_residual_planes_improve() -> None:
    w = torch.randn(32, 64)
    b = build_residual_planes(w, None, 32, 0, 1000, 0, 32)
    assert len(b.epsilon) == 4
    assert b.epsilon[1] >= b.epsilon[3] - 1e-6
    pref = dequant_prefix(b, 3)
    assert pref.shape == w.shape


def test_plane_pool_lru() -> None:
    pools = MultiPlanePools.create(2, 4, [4, 4, 4], 16, torch.device("cpu"))
    ids = torch.tensor([0, 1, 2], dtype=torch.int32)
    slots, src, dst = pools.pools[0].ensure(0, ids)
    assert slots.numel() == 3
    assert src.numel() == 3
    pools.pools[0].copy_rows(dst, torch.ones(3, 16, dtype=torch.uint8))
    assert int(pools.rung[0, 0]) == 1
    pools.demote(0, 0, 0)
    assert int(pools.rung[0, 0]) == 0


def test_kv_pin_and_retier() -> None:
    cfg = tiny_test_config()
    kv = MixedKVManager(
        config=cfg,
        max_batch=1,
        max_seq=64,
        page_tokens=16,
        sink_tokens=4,
        recent_window=16,
        gamma=0.9,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    k = torch.randn(1, cfg.num_key_value_heads, 20, cfg.head_dim)
    v = torch.randn(1, cfg.num_key_value_heads, 20, cfg.head_dim)
    for layer in range(cfg.num_hidden_layers):
        kv.update(layer, k, v)
    assert kv.seq_length() == 20
    # demote a non-pinned page if exists
    for p in kv.pages:
        if not p.pinned:
            kv.retier(p.page_id, KvTier.INT4)
            break
    q = torch.randn(1, cfg.num_attention_heads, 1, cfg.head_dim)
    # decode-style: need full kv from update return; call attention API
    kk, vv = kv.update(
        0,
        torch.randn(1, cfg.num_key_value_heads, 1, cfg.head_dim),
        torch.randn(1, cfg.num_key_value_heads, 1, cfg.head_dim),
    )
    # fix length bump only on last layer — for smoke call attention with current masters
    out, mass = kv.attention(0, q, kk[:, :, :20, :], vv[:, :, :20, :], None, cfg.head_dim**-0.5)
    assert out.shape[0] == 1
    assert mass is not None


def test_is_power_of_two() -> None:
    assert is_power_of_two(64)
    assert not is_power_of_two(63)
