#!/usr/bin/env bash
# Phase-1 GPU install. Usage: source bench/hub/env.sh; bash bench/hub/setup.sh <venv_dir>
# Top-level packages: vLLM (brings torch and the CUDA wheels), this repo with --no-deps, datasets.
set -euo pipefail
VENV="${1:?venv dir, e.g. $BIG/venvs/kv}"
: "${BIG:?source bench/hub/env.sh first}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
python3 -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install -q -U pip uv
cuda_major="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9]*\)\..*/\1/p' | head -1)"
[ -n "$cuda_major" ] || { echo "could not read CUDA Version from nvidia-smi" >&2; exit 1; }
# A CUDA 13 wheel on a CUDA 12 driver makes torch.cuda.is_available() false.
if [ "$cuda_major" -ge 13 ]; then
  uv pip install vllm
else
  uv pip install vllm --torch-backend=cu128
fi
uv pip install -e "$ROOT" --no-deps
uv pip install "datasets>=3.0"
uv cache clean
python - <<'PY'
import torch, vllm
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
print("vllm", vllm.__version__)
assert torch.cuda.is_available(), "CUDA torch not active: do not continue"
import kvmix_vllm  # noqa: F401
print("kvmix_vllm importable")
PY
