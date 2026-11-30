"""Pydantic records for evaluation loaders."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Prompt(BaseModel):
    prompt_id: str
    text: str
    category: str
    sub_category: str
    multiturn: bool
    source: str
    max_tokens: int = Field(gt=0)

    model_config = {"frozen": True}


class EvalRequest(BaseModel):
    """Tokenized request; identical token ids are sent to every system."""

    prompt_id: str
    category: str
    prompt_ids: list[int]
    max_tokens: int = Field(gt=0)

    model_config = {"frozen": True}
