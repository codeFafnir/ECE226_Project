#!/usr/bin/env bash
# P4 on the hub: real calibration + GPTQ planes -> bank, per-rung wikitext2 perplexity gate, derived vLLM checkpoint.
# Usage: BANK_DIR=... DERIVED_DIR=... bash bench/hub/quantize.sh   (resumable per layer)
source "$(dirname "$0")/lib_abr.sh"
: "${BANK_DIR:?}"; : "${DERIVED_DIR:?}"
MODEL_DIR="$(snapshot_dir "$BF16")"
cd "$ROOT"

python -m abrmoe.quant.pipeline --model-dir "$MODEL_DIR" --out-dir "$BANK_DIR" --n-seq 128 --seq-len 2048 \
  --group-size 128 --input-block 256 --seed 0 --min-tokens 256 --expert-chunk 16 --seq-chunk 4

python -m abrmoe.quant.eval_ppl --model-dir "$MODEL_DIR" --bank-dir "$BANK_DIR" --n-seq 16 --seq-len 2048 \
  --seed 1 --seq-chunk 4 --out "$RESULTS/ppl_by_rung.json"

# Gate: perplexity must improve monotonically with rung and rung 3 must be within 5% of BF16.
python - <<PY
import json, sys
p = {int(k): v for k, v in json.load(open("$RESULTS/ppl_by_rung.json"))["ppl_by_rung"].items()}
print(p)
ok = p[1] >= p[2] >= p[3] and p[3] / p[0] < 1.05
print("P4 GATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY

python - <<PY
import json
from abrmoe_vllm.runtime import AbrConfig
cfg = AbrConfig(
    bank_dir="$BANK_DIR", policy="abr", static_rung=1, p1_slots=1, p2_slots=1, layers_per_step=4,
    ema_alpha=0.3, v=1e6, hysteresis=1.1, tau_slo_s=0.05, slack_s=0.004, pcie_bw_bytes_s=12e9,
    disk_bw_bytes_s=2e9, b_soft_frac=0.95, dequant_chunk=16, stats_path="$RESULTS/abr_stats.json",
    stats_every_steps=50)
open("$RESULTS/abr_base_config.json", "w").write(cfg.model_dump_json(indent=2))
PY
python -m abrmoe_vllm.make_checkpoint --src "$MODEL_DIR" --dst "$DERIVED_DIR" --abr-config "$RESULTS/abr_base_config.json"
