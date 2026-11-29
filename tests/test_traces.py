from __future__ import annotations

from abrmoe.traces.capture import capture_tiny_stats, topk_recall
import torch


def test_topk_recall_perfect() -> None:
    p = torch.tensor([[0.5, 0.4, 0.1]])
    assert topk_recall(p, p, 2) == 1.0


def test_capture_runs() -> None:
    s = capture_tiny_stats(0)
    assert 0.0 <= s.attention_top20_mass <= 1.0 + 1e-5
