"""Pure teacher-forced quality math from vLLM prompt_logprobs (top-K approximate KL)."""

from __future__ import annotations

import math

from pydantic import BaseModel


class PositionDist(BaseModel):
    """Next-token distribution at one position, as reported by the server."""

    token_id: int
    logprob: float
    rank: int
    topk: dict[int, float]

    model_config = {"frozen": True}


class SequenceQuality(BaseModel):
    prompt_id: str
    category: str
    n_tokens: int
    nll_ref: float
    nll_student: float
    top1_agreement: float
    mean_kl: float

    model_config = {"frozen": True}


class QualitySummary(BaseModel):
    n_sequences: int
    n_tokens: int
    mean_delta_nll: float
    mean_top1_agreement: float
    mean_kl: float

    model_config = {"frozen": True}


def parse_prompt_logprobs(
    raw: list[dict[str, dict[str, float | int | str]] | None],
    token_ids: list[int],
    start: int,
) -> list[PositionDist]:
    """Extract per-position dists for positions start..end of the scored sequence."""
    if len(raw) != len(token_ids):
        raise ValueError(f"prompt_logprobs length {len(raw)} != sequence length {len(token_ids)}")
    out: list[PositionDist] = []
    for i in range(start, len(token_ids)):
        entry = raw[i]
        if entry is None:
            raise ValueError(f"prompt_logprobs[{i}] is None (start={start})")
        actual = entry.get(str(token_ids[i]))
        if actual is None:
            raise ValueError(f"actual token {token_ids[i]} missing at position {i}")
        out.append(
            PositionDist(
                token_id=token_ids[i],
                logprob=float(actual["logprob"]),
                rank=int(actual["rank"]),
                topk={int(k): float(v["logprob"]) for k, v in entry.items()},
            )
        )
    return out


def topk_kl(ref: PositionDist, student: PositionDist) -> float:
    """KL(ref || student) over ref's top-K tokens plus one tail bucket (approximation)."""
    p = {t: math.exp(lp) for t, lp in ref.topk.items()}
    p_sum = min(1.0, sum(p.values()))
    q_floor = min(math.exp(lp) for lp in student.topk.values())
    q = {t: math.exp(student.topk[t]) if t in student.topk else q_floor for t in p}
    q_sum = min(1.0 - 1e-12, sum(q.values()))
    kl = sum(pt * (math.log(pt) - math.log(q[t])) for t, pt in p.items())
    p_tail = 1.0 - p_sum
    if p_tail > 1e-12:
        kl += p_tail * (math.log(p_tail) - math.log(1.0 - q_sum))
    return max(0.0, kl)


def compare_sequences(
    prompt_id: str,
    category: str,
    ref: list[PositionDist],
    student: list[PositionDist],
) -> SequenceQuality:
    if len(ref) != len(student) or not ref:
        raise ValueError(f"{prompt_id}: length mismatch ref={len(ref)} student={len(student)}")
    n = len(ref)
    return SequenceQuality(
        prompt_id=prompt_id,
        category=category,
        n_tokens=n,
        nll_ref=-sum(d.logprob for d in ref) / n,
        nll_student=-sum(d.logprob for d in student) / n,
        top1_agreement=sum(1 for d in student if d.rank == 1) / n,
        mean_kl=sum(topk_kl(r, s) for r, s in zip(ref, student)) / n,
    )


def summarize_quality(items: list[SequenceQuality]) -> QualitySummary:
    if not items:
        raise ValueError("no sequences to summarize")
    total = sum(i.n_tokens for i in items)

    def wavg(f: list[float]) -> float:
        return sum(v * i.n_tokens for v, i in zip(f, items)) / total

    return QualitySummary(
        n_sequences=len(items),
        n_tokens=total,
        mean_delta_nll=wavg([i.nll_student - i.nll_ref for i in items]),
        mean_top1_agreement=wavg([i.top1_agreement for i in items]),
        mean_kl=wavg([i.mean_kl for i in items]),
    )
