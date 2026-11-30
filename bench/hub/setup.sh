#!/usr/bin/env bash
# P0 install on the hub (no root). Usage: bash bench/hub/setup.sh <venv_dir>
set -euo pipefail
VENV="${1:?venv dir, e.g. ~/venvs/abr}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
python3 -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install -U pip uv
# vLLM pins its own torch; never install torch separately afterwards.
uv pip install vllm
# project deps without touching torch/vllm pins
uv pip install -e "$ROOT" --no-deps
uv pip install safetensors pydantic numpy httpx datasets "transformers>=4.51" tqdm matplotlib pytest fastapi uvicorn
python - <<'PY'
import torch, vllm
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
print("vllm", vllm.__version__)
assert torch.cuda.is_available(), "CUDA torch not active: do not continue"
import vllm.model_executor.layers.fused_moe.fused_moe_method_base  # noqa: F401
print("FusedMoEMethodBase importable")
PY
