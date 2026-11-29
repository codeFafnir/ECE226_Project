"""Quality metrics: KL, top-1 agreement, perplexity helpers."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from pydantic import BaseModel


class KlReport(BaseModel):
    mean_kl: float
    top1_agreement: float
    n_tokens: int

    model_config = {"frozen": True}


def teacher_forced_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
) -> KlReport:
    """KL(teacher || student) averaged over tokens; top-1 agreement.

    logits: [T, V] or [B, T, V]
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("logit shape mismatch")
    s = student_logits.float().reshape(-1, student_logits.shape[-1])
    t = teacher_logits.float().reshape(-1, teacher_logits.shape[-1])
    log_p_s = F.log_softmax(s, dim=-1)
    p_t = F.softmax(t, dim=-1)
    kl = F.kl_div(log_p_s, p_t, reduction="batchmean")
    agree = (s.argmax(-1) == t.argmax(-1)).float().mean()
    return KlReport(
        mean_kl=float(kl.item()),
        top1_agreement=float(agree.item()),
        n_tokens=int(s.shape[0]),
    )


def perplexity_from_nll(nll_sum: float, n_tokens: int) -> float:
    if n_tokens <= 0:
        raise ValueError("n_tokens must be positive")
    return math.exp(nll_sum / n_tokens)
