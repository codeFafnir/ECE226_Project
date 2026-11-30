#!/usr/bin/env bash
# P0 downloads. Usage: HF_HOME=/big/disk bash bench/hub/download.sh
set -euo pipefail
: "${HF_HOME:?set HF_HOME to a disk with >= 120 GB free}"
avail_gb=$(df -BG --output=avail "$HF_HOME" | tail -1 | tr -dc 0-9)
[ "$avail_gb" -ge 120 ] || { echo "only ${avail_gb} GB free under $HF_HOME"; exit 1; }
hf download Qwen/Qwen3-30B-A3B-FP8
hf download Qwen/Qwen3-30B-A3B
