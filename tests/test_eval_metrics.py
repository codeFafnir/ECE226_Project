from __future__ import annotations

import torch

from eval.datasets.speedbench import synthetic_speedbench, turns_to_text
from eval.quality.metrics import perplexity_from_nll, teacher_forced_kl


def test_kl_identical_zero() -> None:
    x = torch.randn(5, 17)
    r = teacher_forced_kl(x, x)
    assert r.mean_kl < 1e-5
    assert r.top1_agreement == 1.0


def test_ppl() -> None:
    assert abs(perplexity_from_nll(0.0, 10) - 1.0) < 1e-9


def test_synthetic_prompts() -> None:
    ps = synthetic_speedbench(3, "coding")
    assert len(ps) == 3
    assert ps[0].category == "coding"


def test_turns() -> None:
    assert "User:" in turns_to_text(["a", "b"])
