"""vLLM adapter against a fake forward context (no vLLM needed)."""

from __future__ import annotations

import sys
import types
from collections import OrderedDict
from pathlib import Path

import pytest
import torch
from torch import nn

import kvmix_vllm.hook as hook
from kvmix.quant import fake_quant

BS, HEADS, DIM, GROUP, NB = 16, 2, 32, 2, 20

ENV = {
    "KVMIX_SELECTOR": "uniform", "KVMIX_HI_BITS": "4", "KVMIX_LO_BITS": "2", "KVMIX_HI_FRAC": "1.0",
    "KVMIX_WINDOW": "32", "KVMIX_SINK": "16", "KVMIX_BLOCK_SIZE": str(BS), "KVMIX_PROBE_FRAC": "0.2",
    "KVMIX_SEED": "0", "KVMIX_STATS": "", "KVMIX_LAYER_CONTROL": "",
}


class FakeImpl:
    scale = DIM**-0.5


class FakeMeta:
    def __init__(self, table: torch.Tensor, seq: int, q_len: int) -> None:
        self.block_table = table[None]
        self.seq_lens = torch.tensor([seq])
        self.query_start_loc = torch.tensor([0, q_len])


class FakeAttention(nn.Module):
    def __init__(self, kv: torch.Tensor) -> None:
        super().__init__()
        self.layer_name = "model.layers.0.self_attn.attn"
        self.kv_cache = [kv]
        self.impl = FakeImpl()
        self.calls = 0

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return query


def _install_ctx(monkeypatch: pytest.MonkeyPatch, holder: dict[str, FakeMeta]) -> None:
    mod = types.ModuleType("vllm.forward_context")

    def get_forward_context() -> types.SimpleNamespace:
        meta = holder["meta"]
        return types.SimpleNamespace(attn_metadata={"model.layers.0.self_attn.attn": meta}, virtual_engine=0)

    mod.get_forward_context = get_forward_context  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.forward_context", mod)


def test_config_from_env() -> None:
    assert hook.config_from_env({}) is None
    parsed = hook.config_from_env(ENV)
    assert parsed is not None and parsed[0].hi_bits == 4 and parsed[0].block_size == BS
    with pytest.raises(KeyError):
        hook.config_from_env({"KVMIX_SELECTOR": "uniform"})


def test_layer_index() -> None:
    assert hook.layer_index("model.layers.17.self_attn.attn") == 17
    with pytest.raises(ValueError):
        hook.layer_index("lm_head")


def test_patched_attention_tiers_cache_and_logs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    g = torch.Generator().manual_seed(0)
    kv = torch.randn(2, NB + 2, BS, HEADS, DIM, generator=g)
    orig = kv.clone()
    table = torch.randperm(NB + 2, generator=g)[:NB]
    holder: dict[str, FakeMeta] = {}
    _install_ctx(monkeypatch, holder)
    stats = tmp_path / "stats.jsonl"
    cfg, _, _ = hook.config_from_env({**ENV, "KVMIX_STATS": str(stats)})  # type: ignore[misc]
    layer = FakeAttention(kv)
    tracked: OrderedDict[tuple[str, int], hook.Tracked] = OrderedDict()
    seq = 12 * BS
    for end in range(64, seq + 1, 64):
        holder["meta"] = FakeMeta(table, end, 64)
        q = torch.randn(64, HEADS * GROUP * DIM, generator=g)
        hook.on_attention(layer, q, cfg, str(stats), "", tracked)
    for i in range(12):
        got, ref = kv[:, table[i]], orig[:, table[i]]
        if 1 <= i < 12 - 2:
            assert torch.allclose(got, fake_quant(ref, 4), atol=1e-6), i
        else:
            assert torch.equal(got, ref), i
    last = stats.read_text().splitlines()[-1]
    assert '"seq_len": 192' in last and '"hi": 18' in last


def test_lbnhc_layout_matches_engine_layout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    g = torch.Generator().manual_seed(1)
    engine = torch.randn(2, NB, BS, HEADS, DIM, generator=g)
    lbnhc = engine.permute(1, 3, 2, 0, 4).reshape(NB, HEADS, BS, 2 * DIM).contiguous()
    table = torch.randperm(NB, generator=g)
    holder: dict[str, FakeMeta] = {}
    _install_ctx(monkeypatch, holder)
    cfg, _, _ = hook.config_from_env({**ENV, "KVMIX_STATS": str(tmp_path / "s")})  # type: ignore[misc]
    seq = 12 * BS

    def run(cache: torch.Tensor) -> None:
        tracked: OrderedDict[tuple[str, int], hook.Tracked] = OrderedDict()
        for end in range(64, seq + 1, 64):
            holder["meta"] = FakeMeta(table, end, 64)
            hook.on_attention(
                FakeAttention(cache), torch.randn(64, HEADS * GROUP * DIM, generator=g),
                cfg, str(tmp_path / "s"), "", tracked,
            )

    run(engine)
    run(lbnhc)
    back = lbnhc.view(NB, HEADS, BS, 2, DIM).permute(3, 0, 2, 1, 4)
    assert torch.allclose(back, engine, atol=1e-6)


def test_lost_request_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    kv = torch.randn(2, NB, BS, HEADS, DIM)
    holder = {"meta": FakeMeta(torch.arange(NB), 128, 64)}
    _install_ctx(monkeypatch, holder)
    cfg, stats, _ = hook.config_from_env({**ENV, "KVMIX_STATS": str(tmp_path / "s")})  # type: ignore[misc]
    tracked: OrderedDict[tuple[str, int], hook.Tracked] = OrderedDict()
    hook.on_attention(FakeAttention(kv), torch.randn(64, HEADS * GROUP * DIM), cfg, stats, "", tracked)
    holder["meta"] = FakeMeta(torch.arange(NB), 256, 64)
    with pytest.raises(RuntimeError, match="lost track"):
        hook.on_attention(FakeAttention(kv), torch.randn(64, HEADS * GROUP * DIM), cfg, stats, "", tracked)


def test_register_patches_attention_class(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mod = types.ModuleType("fake_attn_mod")
    mod.Attention = type("Attention", (FakeAttention,), {})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fake_attn_mod", mod)
    monkeypatch.setattr(hook, "ATTENTION_CLASS_PATHS", (("fake_attn_mod", "Attention"),))
    seen: list[int] = []
    monkeypatch.setattr(hook, "on_attention", lambda *a: seen.append(1))
    cfg, stats, ctl = hook.config_from_env({**ENV, "KVMIX_STATS": str(tmp_path / "s")})  # type: ignore[misc]
    hook.patch_attention(cfg, stats, ctl)
    layer = mod.Attention(torch.zeros(1))  # type: ignore[attr-defined]
    out = layer(torch.ones(2), None, None)
    assert out.tolist() == [1.0, 1.0] and layer.calls == 1 and seen == [1]


def test_layer_control_skips_inactive_layer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    kv = torch.randn(2, NB, BS, HEADS, DIM)
    orig = kv.clone()
    holder = {"meta": FakeMeta(torch.arange(NB), 12 * BS, 12 * BS)}
    _install_ctx(monkeypatch, holder)
    cfg, stats, _ = hook.config_from_env({**ENV, "KVMIX_STATS": str(tmp_path / "s")})  # type: ignore[misc]
    ctl = tmp_path / "layer"
    ctl.write_text("5")
    q = torch.randn(12 * BS, HEADS * GROUP * DIM)
    hook.on_attention(FakeAttention(kv), q, cfg, stats, str(ctl), OrderedDict())
    assert torch.equal(kv, orig)
    ctl.write_text("0")
    hook.on_attention(FakeAttention(kv), q, cfg, stats, str(ctl), OrderedDict())
    assert not torch.equal(kv, orig)
