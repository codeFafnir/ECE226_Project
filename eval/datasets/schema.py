"""Pydantic Prompt records for evaluation loaders."""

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
