#!/usr/bin/env bash
# P0 install on the hub (no root). Usage: source bench/hub/env.sh; bash bench/hub/setup.sh <venv_dir>
set -euo pipefail
VENV="${1:?venv dir, e.g. $BIG/venvs/abr}"
: "${BIG:?source bench/hub/env.sh first}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install -q -U pip uv
# vLLM pins torch and already brings transformers, safetensors, pydantic, numpy, httpx, fastapi, uvicorn, tqdm.
uv pip install vllm
# Idempotent: re-running after a crash skips what is installed. setuptools ships with vLLM's env, so no isolated build env.
uv pip install -e "$ROOT" --no-deps --no-build-isolation
# Only what vLLM does not provide: SPEED-Bench loading and the Triton parity test.
uv pip install datasets pytest
# No `uv cache clean`: the venv hardlinks the cache, so it frees no space and deleting ~200 packages' files stalls the pod.
python - <<'PY'
import torch, vllm
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
print("vllm", vllm.__version__)
assert torch.cuda.is_available(), "CUDA torch not active: do not continue"
import vllm.model_executor.layers.fused_moe.fused_moe_method_base  # noqa: F401
print("FusedMoEMethodBase importable")
PY
