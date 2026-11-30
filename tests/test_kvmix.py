"""KV mixed-precision: quantizer, selectors, saliency, and in-place tiering on a paged cache."""

from __future__ import annotations

import math

import pytest
import torch

from kvmix.engine import TIER_HI, TIER_LO, apply_step, new_state, probe_saliency, tier_counts
from kvmix.policy import (
    KvMixConfig,
    Selector,
    aged_bits,
    hi_frac_for_budget,
    overall_bits,
    select_hi,
    stable_random,
)
from kvmix.quant import effective_bits, fake_quant

BS, HEADS, DIM, GROUP = 16, 2, 32, 2


def _cfg(selector: Selector, hi_bits: int, lo_bits: int, hi_frac: float) -> KvMixConfig:
    return KvMixConfig(
        selector=selector, hi_bits=hi_bits, lo_bits=lo_bits, hi_frac=hi_frac,
        window=32, sink=16, block_size=BS, probe_frac=0.2, seed=0,
    )


def test_fake_quant_error_shrinks_with_bits() -> None:
    x = torch.randn(64, HEADS, 128)
    errs = [(fake_quant(x, b) - x).pow(2).mean().item() for b in (2, 3, 4, 8)]
    assert errs == sorted(errs, reverse=True)
    assert errs[-1] < 1e-4 * x.pow(2).mean().item()


def test_fake_quant_preserves_shape_and_dtype() -> None:
    x = torch.randn(3, 5, 128, dtype=torch.bfloat16)
    y = fake_quant(x, 4)
    assert y.shape == x.shape and y.dtype == x.dtype


def test_budget_accounting() -> None:
    f = hi_frac_for_budget(2.5, 4, 2)
    assert f == pytest.approx(0.25)
    assert aged_bits(f, 4, 2, 128) == pytest.approx(2.5 + 0.25)
    assert overall_bits(1000, 16, 32, 3.0) == pytest.approx((16 * 48 + 3.0 * 952) / 1000)
    assert effective_bits(4, 128) == pytest.approx(4.25)
    with pytest.raises(ValueError):
        hi_frac_for_budget(5.0, 4, 2)


def test_select_hi_count_and_topk() -> None:
    scores = torch.arange(20.0)[:, None].expand(20, 3).clone()
    m = select_hi(scores, 0.25)
    assert m.sum(dim=0).tolist() == [5, 5, 5]
    assert m[15:].all() and not m[:15].any()
    assert select_hi(scores, 0.0).sum() == 0
    assert select_hi(scores, 1.0).all()


def test_stable_random_deterministic_and_bounded() -> None:
    idx = torch.arange(50)
    a, b = stable_random(idx, 4, 3, 7), stable_random(idx, 4, 3, 7)
    assert torch.equal(a, b) and a.min() >= 0 and a.max() < 1
    assert not torch.equal(a, stable_random(idx, 4, 4, 7))


def test_probe_saliency_matches_zipcache_normalized_column_mean() -> None:
    s, h, d = 12, 2, 8
    q, k = torch.randn(s, h, d), torch.randn(s, h, d)
    sal, nnz = probe_saliency(q, k, torch.arange(s), 1.0)
    logits = torch.einsum("phd,shd->hps", q, k).masked_fill(
        torch.arange(s)[None, :] > torch.arange(s)[:, None], float("-inf")
    )
    a = logits.softmax(-1)  # [h, p, s]
    expected = a.sum(dim=1).T / (s - torch.arange(s)).float()[:, None]
    assert torch.allclose(sal / nnz[:, None], expected, atol=1e-5)
    assert nnz.tolist() == [float(s - t) for t in range(s)]


def _paged(n_blocks: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    total = n_blocks + 3
    kv = torch.randn(2, total, BS, HEADS, DIM, generator=g)
    blocks = torch.randperm(total, generator=g)[:n_blocks]
    return kv, blocks


def _run_chunks(cfg: KvMixConfig, kv: torch.Tensor, blocks: torch.Tensor, seq: int, chunk: int):
    state = new_state(len(blocks), BS, HEADS, kv.device)
    g = torch.Generator().manual_seed(1)
    for end in range(chunk, seq + 1, chunk):
        q = torch.randn(chunk, HEADS * GROUP, DIM, generator=g)
        apply_step(cfg, kv, blocks, end, q, DIM**-0.5, 0, state)
    return state


def test_uniform_hi_frac_one_equals_fake_quant_on_aged_blocks() -> None:
    n_blocks, seq = 12, 12 * BS
    kv, blocks = _paged(n_blocks, 0)
    orig = kv.clone()
    state = _run_chunks(_cfg("uniform", 4, 2, 1.0), kv, blocks, seq, 32)
    sink_b, win_b = 1, 2
    for i in range(n_blocks):
        got, ref = kv[:, blocks[i]], orig[:, blocks[i]]
        if sink_b <= i < n_blocks - win_b:
            assert torch.allclose(got, fake_quant(ref, 4), atol=1e-6), i
        else:
            assert torch.equal(got, ref), i
    assert (state.tier[sink_b : n_blocks - win_b] == TIER_HI).all()


@pytest.mark.parametrize("selector", ["window", "h2o", "zipcache", "keynorm", "random", "uniform"])
def test_budget_and_protection(selector: Selector) -> None:
    n_blocks, seq = 40, 40 * BS
    kv, blocks = _paged(n_blocks, 1)
    orig = kv.clone()
    state = _run_chunks(_cfg(selector, 4, 2, 0.25), kv, blocks, seq, 32)
    assert torch.equal(kv[:, blocks[0]], orig[:, blocks[0]])
    assert torch.equal(kv[:, blocks[-2:]], orig[:, blocks[-2:]])
    new, hi, lo = tier_counts(state, n_blocks)
    aged = (n_blocks - 2 - 1) * HEADS
    assert new == 3 * HEADS and hi + lo == aged
    assert hi <= math.ceil(0.25 * (n_blocks - 3)) * HEADS and lo > 0
    assert (state.tier[1 : n_blocks - 2] != 0).all()
    assert TIER_HI != TIER_LO


def test_zipcache_keeps_attended_block_high() -> None:
    n_blocks, seq = 20, 20 * BS
    kv, blocks = _paged(n_blocks, 2)
    target = 5
    kv[0, blocks[target]] = 6.0  # keys aligned with the (constant) queries below
    state = new_state(n_blocks, BS, HEADS, kv.device)
    cfg = _cfg("zipcache", 8, 2, 0.1)
    q = torch.ones(32, HEADS * GROUP, DIM)
    for end in range(32, seq + 1, 32):
        apply_step(cfg, kv, blocks, end, q, DIM**-0.5, 0, state)
    assert (state.tier[target] == TIER_HI).all()
