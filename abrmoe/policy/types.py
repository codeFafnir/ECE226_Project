"""Pydantic state/observation/action types for the unified ABR controller."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, Field


class KvTier(str, Enum):
    BF16 = "bf16"
    FP8 = "fp8"
    INT4 = "int4"
    INT2 = "int2"
    EVICTED = "evicted"


class ExpertState(BaseModel):
    layer_id: int
    expert_id: int
    rung: int = Field(ge=0, le=3)  # 0=absent, 1=P0, 2=P0+P1, 3=P0+P1+P2
    on_host: bool
    on_disk: bool
    bytes_resident: int = Field(ge=0)

    model_config = {"frozen": True}


class KvPageState(BaseModel):
    seq_id: int
    layer_id: int
    page_id: int
    tier: KvTier
    importance: float
    pinned: bool
    bytes: int = Field(ge=0)

    model_config = {"frozen": True}


class Observation(BaseModel):
    """Per-step controller inputs (host-side snapshot)."""

    step: int
    layer_id: int
    predicted_expert_probs: list[float]
    predicted_gate_sq: list[float]
    expert_epsilons: list[list[float]]  # [E][rung]
    kv_page_importance: list[float]
    kv_tier_epsilons: dict[str, float]
    expert_bytes_per_plane: int
    kv_bytes_by_tier: dict[str, int]
    m_used: int
    b_soft: int
    b_hard: int
    stall_budget_s: float
    pcie_bw_bytes_s: float
    disk_bw_bytes_s: float
    q_m: float
    q_s: float
    q_h: float
    slack_s: float
    experts: list[ExpertState]
    kv_pages: list[KvPageState]

    model_config = {"frozen": True}


class ControllerParams(BaseModel):
    v: float
    hysteresis: float
    tau_slo: float
    gamma_importance: float
    sink_tokens: int
    recent_window_tokens: int
    page_tokens: int
    max_rung: int

    model_config = {"frozen": True}


class FetchPlane(BaseModel):
    kind: Literal["fetch_plane"] = "fetch_plane"
    layer_id: int
    expert_id: int
    plane: int  # 0,1,2
    source: Literal["host", "disk"]


class DemotePlane(BaseModel):
    kind: Literal["demote_plane"] = "demote_plane"
    layer_id: int
    expert_id: int
    plane: int


class SkipExpert(BaseModel):
    kind: Literal["skip"] = "skip"
    layer_id: int
    expert_id: int


class RefinePlane(BaseModel):
    kind: Literal["refine"] = "refine"
    layer_id: int
    expert_id: int
    plane: int


class PromoteHost(BaseModel):
    kind: Literal["promote"] = "promote"
    layer_id: int
    expert_id: int
    plane: int


class RetierKV(BaseModel):
    kind: Literal["retier_kv"] = "retier_kv"
    seq_id: int
    layer_id: int
    page_id: int
    target_tier: KvTier


class EvictKV(BaseModel):
    kind: Literal["evict_kv"] = "evict_kv"
    seq_id: int
    layer_id: int
    page_id: int


Action = Annotated[
    FetchPlane | DemotePlane | SkipExpert | RefinePlane | PromoteHost | RetierKV | EvictKV,
    Field(discriminator="kind"),
]


class ActionBatch(BaseModel):
    actions: list[Action]
