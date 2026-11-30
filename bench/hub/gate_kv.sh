#!/usr/bin/env bash
# Hour 0-1 gate: model, vLLM API dump, data, and which KV paths actually start on this GPU (sm_86).
# Usage: source bench/hub/env.sh; bash bench/hub/run_logged.sh gate bash bench/hub/gate_kv.sh
# Output: $KV_DIR/gate/{vllm_api.md,status.tsv}; stop and read both before running anything else.
source "$(dirname "$0")/lib.sh"
GATE="$KV_DIR/gate"
SOURCE="${SOURCE:-pg19}"
mkdir -p "$GATE"
cd "$ROOT"

bash bench/hub/download.sh "$MODEL"
python bench/hub/dump_vllm_api.py --out "$GATE/vllm_api.md"
python -m eval.datasets.longctx --tokenizer "$MODEL" --source "$SOURCE" --out-dir "$DATA_DIR" \
  --ctx-lens 8192 16384 --n-per-len 8 --depths 0.1 0.5 0.9 --niah-seeds 0 1 2 3 4 --seed 0 --perf-max-tokens 128

smoke() {  # <name> <extra vllm args...>
  local name="$1"; shift
  if serve_quality "gate_$name" "$@" && python bench/hub/smoke.py --base-url "$BASE_URL" \
       --model-name "$SERVED_NAME" --docs "$DATA_DIR/docs.jsonl" --n-tokens 2048; then
    printf "%s\tPASS\n" "$name" >>"$GATE/status.tsv"
  else
    printf "%s\tFAIL\tsee %s/gate_%s.log\n" "$name" "$LOG_DIR" "$name" >>"$GATE/status.tsv"
  fi
  stop_server
}

: >"$GATE/status.tsv"
for dtype in auto int8_per_token_head int4_per_token_head fp8_per_token_head \
             turboquant_4bit_nc turboquant_3bit_nc turboquant_k8v4; do
  smoke "$dtype" --kv-cache-dtype "$dtype"
done

# plugin: uniform INT4 on every aged block; also checks layer-0 stats are written
(
  kvmix_env uniform 4 2 1.0 "$GATE/plugin_stats.jsonl" ""
  smoke plugin_uniform4 --kv-cache-dtype auto
)
[ -s "$GATE/plugin_stats.jsonl" ] && echo "plugin stats ok: $(tail -1 "$GATE/plugin_stats.jsonl")" || echo "plugin wrote no stats: plugin not loaded"
cat "$GATE/status.tsv"
