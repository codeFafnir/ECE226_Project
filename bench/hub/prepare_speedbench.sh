#!/usr/bin/env bash
# Build unmasked SPEED-Bench parquet for the three splits that fit an L4.
# Usage: source bench/hub/env.sh and activate the venv first.
set -euo pipefail
: "${BIG:?source bench/hub/env.sh first}"
: "${VIRTUAL_ENV:?activate the kv venv first}"
SRC="$BIG/src/TensorRT-Model-Optimizer"
if [ ! -d "$SRC/.git" ]; then
  git clone --depth 1 --branch main https://github.com/NVIDIA/TensorRT-Model-Optimizer.git "$SRC"
fi
uv pip install pandas tiktoken pyarrow
export PYTHONPATH="$SRC/examples/specdec_bench${PYTHONPATH:+:$PYTHONPATH}"
for cfg in qualitative throughput_1k throughput_8k; do
  out="$BIG/speedbench/speed/$cfg/test.parquet"
  if [ -s "$out" ]; then
    echo "have $out"
    continue
  fi
  python "$SRC/examples/specdec_bench/prepare_data.py" --dataset speed --config "$cfg" \
    --output_dir "$BIG/speedbench"
done
