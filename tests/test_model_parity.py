"""Phase 1: tiny random model forward + generate smoke."""

from __future__ import annotations

import torch

from abrmoe.model.config import tiny_test_config
from abrmoe.model.model import Qwen3MoeLM, make_default_kv


def test_tiny_forward_shape() -> None:
    cfg = tiny_test_config()
    device = torch.device("cpu")
    model = Qwen3MoeLM(cfg, None, device, torch.float32)
    model.init_weights(0)
    model.eval()
    kv = make_default_kv(cfg, 2, 64, device, torch.float32)
    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    logits = model.forward(ids, kv, None)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert torch.isfinite(logits).all()


def test_generate_grows() -> None:
    cfg = tiny_test_config()
    device = torch.device("cpu")
    model = Qwen3MoeLM(cfg, None, device, torch.float32)
    model.init_weights(1)
    model.eval()
    kv = make_default_kv(cfg, 1, 64, device, torch.float32)
    ids = torch.randint(0, cfg.vocab_size, (1, 4))
    out = model.generate(ids, kv, 3, 0.0)
    assert out.shape == (1, 7)


def test_deterministic_seed() -> None:
    cfg = tiny_test_config()
    device = torch.device("cpu")

    def once(seed: int) -> torch.Tensor:
        m = Qwen3MoeLM(cfg, None, device, torch.float32)
        m.init_weights(seed)
        m.eval()
        kv = make_default_kv(cfg, 1, 32, device, torch.float32)
        ids = torch.arange(8)[None, :] % cfg.vocab_size
        return m.forward(ids, kv, None)

    a = once(42)
    b = once(42)
    assert torch.allclose(a, b)
