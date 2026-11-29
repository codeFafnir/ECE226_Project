"""Lookahead + EWMA routing predictor. Pure functions."""

from __future__ import annotations

import math


def ewma_update(prev: list[float], obs: list[float], alpha: float) -> list[float]:
    if len(prev) != len(obs):
        raise ValueError(f"ewma length mismatch {len(prev)} vs {len(obs)}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha out of range: {alpha}")
    return [alpha * o + (1.0 - alpha) * p for p, o in zip(prev, obs)]


def blend_lookahead(
    lookahead_probs: list[float],
    ewma_probs: list[float],
    blend: float,
) -> list[float]:
    """pi_hat = blend * lookahead + (1-blend) * ewma; renormalize."""
    if len(lookahead_probs) != len(ewma_probs):
        raise ValueError("blend length mismatch")
    if not (0.0 <= blend <= 1.0):
        raise ValueError(f"blend out of range: {blend}")
    raw = [blend * a + (1.0 - blend) * b for a, b in zip(lookahead_probs, ewma_probs)]
    s = sum(raw)
    if s <= 0.0:
        n = len(raw)
        return [1.0 / n] * n
    return [x / s for x in raw]


def softmax_logits(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]
