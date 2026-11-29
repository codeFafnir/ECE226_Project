"""Minimal OpenAI-compatible server for ABR-MoE evaluation."""

from __future__ import annotations

import time

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

from abrmoe.model.config import ModelConfig, tiny_test_config
from abrmoe.model.model import Qwen3MoeLM, make_default_kv

app = FastAPI(title="ABR-MoE")


class _Runtime(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    model: Qwen3MoeLM
    cfg: ModelConfig
    device: torch.device
    dtype: torch.dtype


_RUNTIME: _Runtime | None = None


class CompletionRequest(BaseModel):
    model: str
    prompt: str | list[str]
    max_tokens: int = Field(gt=0)
    temperature: float
    stream: bool


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    max_tokens: int = Field(gt=0)
    temperature: float
    stream: bool


def _ensure_model() -> _Runtime:
    global _RUNTIME
    if _RUNTIME is not None:
        return _RUNTIME
    cfg = tiny_test_config()
    device = torch.device("cpu")
    dtype = torch.float32
    model = Qwen3MoeLM(cfg, None, device, dtype)
    model.init_weights(0)
    model.eval()
    _RUNTIME = _Runtime(model=model, cfg=cfg, device=device, dtype=dtype)
    return _RUNTIME


def _tokenize_stub(text: str, vocab: int) -> torch.Tensor:
    ids = [(ord(c) + i) % vocab for i, c in enumerate(text[:64])] or [1]
    return torch.tensor([ids], dtype=torch.long)


@torch.no_grad()
def _generate(prompt: str, max_tokens: int, temperature: float) -> str:
    rt = _ensure_model()
    kv = make_default_kv(rt.cfg, 1, 256, rt.device, rt.dtype)
    input_ids = _tokenize_stub(prompt, rt.cfg.vocab_size).to(rt.device)
    out = rt.model.generate(input_ids, kv, max_tokens, temperature)
    return " ".join(str(int(x)) for x in out[0, input_ids.shape[1] :].tolist())


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/completions")
def completions(req: CompletionRequest) -> dict[str, object]:
    prompt = req.prompt if isinstance(req.prompt, str) else req.prompt[0]
    t0 = time.time()
    text = _generate(prompt, req.max_tokens, req.temperature)
    return {
        "id": "abrmoe-cmpl",
        "object": "text_completion",
        "created": int(t0),
        "model": req.model,
        "choices": [{"text": text, "index": 0, "finish_reason": "length"}],
        "usage": {
            "prompt_tokens": len(prompt),
            "completion_tokens": req.max_tokens,
            "total_tokens": len(prompt) + req.max_tokens,
        },
    }


@app.post("/v1/chat/completions")
def chat(req: ChatRequest) -> dict[str, object]:
    prompt = "\n".join(f"{m.role}: {m.content}" for m in req.messages)
    text = _generate(prompt, req.max_tokens, req.temperature)
    return {
        "id": "abrmoe-chat",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "length",
            }
        ],
    }


def main() -> None:
    uvicorn.run("abrmoe.server.app:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
