#!/usr/bin/env bash
# Download one HF repo. Usage: HF_HOME=/big/disk bash bench/hub/download.sh <repo_id>
set -euo pipefail
REPO="${1:?hf repo id, e.g. AIDC-AI/Marco-Nano-Instruct}"
: "${HF_HOME:?set HF_HOME to a disk with >= 20 GB free}"
avail_gb=$(df -BG --output=avail "$HF_HOME" | tail -1 | tr -dc 0-9)
[ "$avail_gb" -ge 20 ] || { echo "only ${avail_gb} GB free under $HF_HOME"; exit 1; }
hf download "$REPO"
