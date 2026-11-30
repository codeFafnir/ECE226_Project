#!/usr/bin/env bash
# P0 downloads, one model per run (resumable). Usage: bash bench/hub/download.sh Qwen/Qwen3-30B-A3B-FP8
# Models: Qwen/Qwen3-30B-A3B-FP8 (~31 GB, R1), Qwen/Qwen3-30B-A3B (~61 GB, R2, reference, quantization source).
set -euo pipefail
MODEL="${1:?model id}"
: "${HF_HOME:?source bench/hub/env.sh first}"
avail_gb=$(df -BG --output=avail "$HF_HOME" | tail -1 | tr -dc 0-9)
[ "$avail_gb" -ge 70 ] || { echo "only ${avail_gb} GB free under $HF_HOME"; exit 1; }
# Resumable: partial files continue, so a dropped connection just retries.
for attempt in 1 2 3 4 5; do
  hf download "$MODEL" --max-workers 1 && exit 0
  echo "download attempt $attempt failed, retrying in 20 s"; sleep 20
done
exit 1
