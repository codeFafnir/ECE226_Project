from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from abrmoe.store.expert_cache import ExpertCache, choose_slot_count
from abrmoe_vllm.bf16_hook import split_w13
from eval.datasets.curate_expert import curate

L, E, H, I = 2, 8, 8, 8


def _weights() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    gate = torch.randn(L, E, I, H, generator=g)
    up = torch.randn(L, E, I, H, generator=g)
    down = torch.randn(L, E, H, I, generator=g)
    return gate, up, down


def _reference(gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor, layer: int, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    token = torch.arange(ids.shape[0]).repeat_interleave(ids.shape[1])
    flat_ids, flat_w = ids.reshape(-1), w.reshape(-1)
    for e in torch.unique(ids).tolist():
        sel = flat_ids == e
        xs = x[token[sel]]
        hid = F.silu(F.linear(xs, gate[layer, e])) * F.linear(xs, up[layer, e])
        out.index_add_(0, token[sel], F.linear(hid, down[layer, e]) * flat_w[sel].unsqueeze(-1))
    return out


def test_pull_matches_full_weights_and_counts(tmp_path: Path) -> None:
    gate, up, down = _weights()
    cache = ExpertCache(gate, up, down, 2, torch.device("cpu"), str(tmp_path / "s.json"))
    x = torch.randn(4, H)
    ids = torch.tensor([[0, 1], [2, 3], [0, 2], [1, 3]])
    w = torch.full((4, 2), 0.5)
    got = cache.apply(0, x, ids, w)
    ref = _reference(gate, up, down, 0, x, ids, w)
    assert torch.allclose(got, ref, atol=1e-5)
    assert cache.stats.pull_misses == 4
    assert cache.stats.pull_hits + cache.stats.pull_misses == 4
    assert cache.stats.slot_evictions > 0
    assert torch.equal(cache.cpu_gate, gate)
    assert torch.equal(cache.cpu_up, up)
    assert torch.equal(cache.cpu_w2, down)


def test_slack_stops_missing_after_warmup(tmp_path: Path) -> None:
    gate, up, down = _weights()
    cache = ExpertCache(gate, up, down, E, torch.device("cpu"), str(tmp_path / "s.json"))
    x = torch.randn(4, H)
    ids = torch.tensor([[0, 1]] * 4)
    w = torch.full((4, 2), 0.5)
    cache.apply(0, x, ids, w)
    cache.end_step()
    misses = cache.stats.pull_misses
    evicted = cache.stats.slot_evictions
    cache.apply(0, x, ids, w)
    assert cache.stats.slot_evictions == evicted == 0
    assert cache.stats.pull_misses == misses


def test_pinned_expert_survives_demand(tmp_path: Path) -> None:
    gate, up, down = _weights()
    cache = ExpertCache(gate, up, down, 4, torch.device("cpu"), str(tmp_path / "s.json"))
    x = torch.randn(1, H)
    w = torch.ones(1, 2)
    hot = torch.tensor([[0, 1]])
    cache.apply(0, x, hot, w)
    cache.end_step()
    cache.apply(0, x, hot, w)
    cache.end_step()
    assert int(cache.pinned[0, 0]) == 1
    assert int(cache.pinned[0, 1]) == 1
    assert int(cache.pinned[0].sum()) == 2
    cache.apply(0, x, torch.tensor([[2, 3]]), w)
    got = cache.apply(0, x, torch.tensor([[4, 5]]), w)
    ref = _reference(gate, up, down, 0, x, torch.tensor([[4, 5]]), w)
    assert torch.allclose(got, ref, atol=1e-5)
    assert int(cache.slot_for_id[0, 0]) >= 0
    assert int(cache.slot_for_id[0, 1]) >= 0
    assert int(cache.stats.pin_evictions) == 0


def test_full_cache_prefetch_copies_nothing(tmp_path: Path) -> None:
    gate, up, down = _weights()
    cache = ExpertCache(gate, up, down, 4, torch.device("cpu"), str(tmp_path / "s.json"))
    x = torch.randn(1, H)
    w = torch.ones(1, 2)
    cache.apply(0, x, torch.tensor([[0, 1]]), w)
    assert cache.stats.prefetch_issued > 0
    assert cache.resident(1) == 4
    issued = cache.stats.prefetch_issued
    evicted = cache.stats.slot_evictions
    cache.apply(0, x, torch.tensor([[0, 1]]), w)
    assert cache.stats.prefetch_issued == issued
    assert cache.stats.slot_evictions == evicted
    assert cache.stats.demotes == 0
    cache.dump()
    assert (tmp_path / "s.json").exists()


def test_prefetch_hit_counts_router_selection(tmp_path: Path) -> None:
    gate, up, down = _weights()
    cache = ExpertCache(gate, up, down, 4, torch.device("cpu"), str(tmp_path / "s.json"))
    x = torch.randn(1, H)
    w = torch.ones(1, 2)
    cache.apply(0, x, torch.tensor([[0, 1]]), w)
    hits = cache.stats.prefetch_hits
    cache.apply(1, x, torch.tensor([[0, 1]]), w)
    assert cache.stats.prefetch_hits > hits
    assert cache.stats.prefetch_hits <= cache.stats.prefetch_issued


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda")
def test_cuda_experts_match_the_reference(tmp_path: Path) -> None:
    pytest.importorskip("vllm")
    gate, up, down = _weights()
    device = torch.device("cuda")
    cache = ExpertCache(gate, up, down, 4, device, str(tmp_path / "s.json"))
    x = torch.randn(4, H, device=device)
    ids = torch.tensor([[0, 1], [2, 3], [0, 2], [1, 3]], device=device)
    w = torch.full((4, 2), 0.5, device=device)
    got = cache.apply(0, x, ids, w)
    ref = _reference(gate, up, down, 0, x.cpu(), ids.cpu(), w.cpu()).to(device)
    assert torch.allclose(got, ref, atol=1e-4)


def test_choose_slot_count_stays_until_the_working_set_exceeds_32() -> None:
    assert choose_slot_count(24) == 32
    assert choose_slot_count(32) == 32
    assert choose_slot_count(33) == 64


def test_split_w13_halves_the_fused_projection() -> None:
    w13 = torch.arange(2 * 4 * 3).reshape(2, 4, 3)
    gate, up = split_w13(w13)
    assert gate.shape == (2, 2, 3)
    assert torch.equal(gate, w13[:, :2, :])
    assert torch.equal(up, w13[:, 2:, :])


def test_curate_takes_longest_in_each_category() -> None:
    rows = []
    for cat, n in (("low_entropy", 50), ("high_entropy", 30), ("mixed", 30)):
        for i in range(n):
            rows.append({"prompt_id": f"{cat}-{i}", "category": cat, "prompt_ids": [1] * (i + 1), "max_tokens": 8})
    picked = curate(rows, 0)
    again = curate(rows, 0)
    assert [r["prompt_id"] for r in picked] == [r["prompt_id"] for r in again]
    assert len(picked) == 96
    assert sum(r["category"] == "low_entropy" for r in picked) == 48
    assert min(len(r["prompt_ids"]) for r in picked if r["category"] == "low_entropy") == 3
