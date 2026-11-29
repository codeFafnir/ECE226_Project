"""Harmonic-mean bandwidth estimator (ABR practice). Pure functions."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BwSample(BaseModel):
    bytes_moved: int = Field(gt=0)
    seconds: float = Field(gt=0.0)

    model_config = {"frozen": True}


def harmonic_mean_bw(samples: list[BwSample]) -> float:
    """Return bytes/s harmonic mean; 0.0 if empty."""
    if not samples:
        return 0.0
    inv_sum = 0.0
    for s in samples:
        rate = s.bytes_moved / s.seconds
        inv_sum += 1.0 / rate
    return len(samples) / inv_sum


def stall_seconds(nbytes: int, bw_bytes_s: float, slack_s: float) -> float:
    """Positive stall if transfer exceeds remaining slack."""
    if bw_bytes_s <= 0.0:
        return float("inf") if nbytes > 0 else 0.0
    t = nbytes / bw_bytes_s
    excess = t - slack_s
    return excess if excess > 0.0 else 0.0
