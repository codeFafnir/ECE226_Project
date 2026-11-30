#!/usr/bin/env bash
# P3: vLLM baselines on real SPEED-Bench. Resumable: re-running skips finished request ids.
# Prereq: prepared requests files from `python -m eval.datasets.prepare_requests` under $REQ_DIR.
# Usage: REQ_DIR=... BUDGETS="16 24 32" CONCURRENCY="1 4 16" bash bench/hub/run_baselines.sh
source "$(dirname "$0")/lib.sh"
: "${REQ_DIR:?dir with qualitative.jsonl, throughput_1k.jsonl, throughput_8k.jsonl}"
BUDGETS="${BUDGETS:-16 24 32}"
CONCURRENCY="${CONCURRENCY:-1 4 16}"
SPLITS="${SPLITS:-qualitative throughput_1k throughput_8k}"

# BF16 reference: one server with offload sized to the pod RAM (see lib.sh), GPU util from the remainder.
if [ ! -s "$REF" ]; then
  mkdir -p "$(dirname "$REF")"
  ref_util=$(util_for_budget "$((BF16_GB - REF_OFFLOAD_GB + OFFLOAD_OVERHEAD_GB))")
  start_server reference "$BF16" --dtype bfloat16 --gpu-memory-utilization "$ref_util" \
    --cpu-offload-gb "$REF_OFFLOAD_GB" --max-model-len "$MAXLEN"
  python -m eval.reference --base-url "$BASE_URL" --model-name "$SERVED_NAME" \
    --requests "$REQ_DIR/qualitative.jsonl" --out "$REF" --top-k "$TOPK" --concurrency 4
  stop_server
fi

# R2: BF16 + CPU offload sized to the budget; budgets needing more than OFFLOAD_MAX_GB of host RAM do not fit.
for budget in $BUDGETS; do
  util=$(util_for_budget "$budget")
  offload=$(offload_gb_for_budget "$budget")
  if [ "$offload" -le "$OFFLOAD_MAX_GB" ] && start_server "r2_b${budget}" "$BF16" --dtype bfloat16 \
       --gpu-memory-utilization "$util" --cpu-offload-gb "$offload" --max-model-len "$MAXLEN"; then
    eval_system r2_bf16_offload "$budget"
  else
    echo "does_not_fit" > "$RESULTS/r2_bf16_offload_b${budget}.status"
  fi
  stop_server
done

for budget in $BUDGETS; do
  util=$(util_for_budget "$budget")
  if start_server "r1_b${budget}" "$FP8" --gpu-memory-utilization "$util" --max-model-len "$MAXLEN"; then
    eval_system r1_vllm_fp8 "$budget"
  else
    echo "does_not_fit" > "$RESULTS/r1_vllm_fp8_b${budget}.status"
  fi
  stop_server
done
