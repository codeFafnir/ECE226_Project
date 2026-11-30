#!/usr/bin/env bash
# P3: vLLM baselines on real SPEED-Bench. Resumable: re-running skips finished request ids.
# Prereq: prepared requests files from `python -m eval.datasets.prepare_requests` under $REQ_DIR.
# Usage: REQ_DIR=... BUDGETS="16 24 32" CONCURRENCY="1 4 16" bash bench/hub/run_baselines.sh
source "$(dirname "$0")/lib_abr.sh"
: "${REQ_DIR:?dir with qualitative.jsonl, throughput_1k.jsonl, throughput_8k.jsonl}"
BUDGETS="${BUDGETS:-16 24 32}"
CONCURRENCY="${CONCURRENCY:-1 4 16}"
SPLITS="${SPLITS:-qualitative throughput_1k throughput_8k}"

# BF16 reference without a BF16 server: FP8 generates greedy continuations, layer-wise BF16 teacher-forces them.
if [ ! -s "$REF" ]; then
  start_server r1_continuations "$FP8" --gpu-memory-utilization 0.85 --max-model-len "$MAXLEN"
  python -m eval.continuations --base-url "$BASE_URL" --model-name "$SERVED_NAME" \
    --requests "$REQ_DIR/qualitative.jsonl" --out "$CONT" --concurrency 4
  stop_server
  python -m eval.reference_bf16 --model-dir "$(snapshot_dir "$BF16")" --continuations "$CONT" \
    --out "$REF" --top-k "$TOPK" --seqs-per-pass "$REF_SEQS_PER_PASS"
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
