#!/usr/bin/env bash
# Build unmasked SPEED-Bench parquet for the three splits that fit an L4.
# Usage: source bench/hub/env.sh and activate the venv first.
set -euo pipefail
: "${BIG:?source bench/hub/env.sh first}"
: "${VIRTUAL_ENV:?activate the kv venv first}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="$BIG/src/TensorRT-Model-Optimizer"
if [ ! -d "$SRC/.git" ]; then
  git clone --depth 1 --branch main https://github.com/NVIDIA/TensorRT-Model-Optimizer.git "$SRC"
fi
uv pip install pandas tiktoken pyarrow
export PYTHONPATH="$SRC/examples/specdec_bench${PYTHONPATH:+:$PYTHONPATH}"
# cais/hle is gated. prepare_speed_rows.py drops those rows and resolves the rest.
python "$ROOT/bench/hub/prepare_speed_rows.py"
