#!/usr/bin/env bash
# Uncompressed KV (--kv-cache-dtype auto, plugin off) vs zipcache mixed KV on SPEED-Bench.
# Usage: REQ_DIR=... bash bench/hub/run_speed_kv.sh
# Smoke: MAX_EXAMPLES=20 SPLITS=qualitative BUDGETS=3.0:4:2 OUT_ROOT=$KV_DIR/speed_smoke bash bench/hub/run_speed_kv.sh
source "$(dirname "$0")/lib.sh"
: "${REQ_DIR:?dir with <split>.jsonl from prepare_requests}"
SPLITS="${SPLITS:-qualitative throughput_1k throughput_8k}"
BUDGETS="${BUDGETS:-2.5:4:2 3.0:4:2 4.5:8:4}"
PERF_C="${PERF_C:-1 4}"
MAX_EXAMPLES="${MAX_EXAMPLES:-0}"
QUALITY_FRAC="${QUALITY_FRAC:-0.05}"
QUALITY_SEED="${QUALITY_SEED:-0}"
OUT_ROOT="${OUT_ROOT:-$KV_DIR/speed}"
cd "$ROOT"

requests_for() {  # <split> -> path on stdout
  local split="$1" src="$REQ_DIR/${split}.jsonl" dst
  [ -s "$src" ] || { echo "missing $src" >&2; return 1; }
  if [ "$MAX_EXAMPLES" = 0 ]; then
    printf '%s\n' "$src"
    return 0
  fi
  dst="$OUT_ROOT/$split/requests.head"
  mkdir -p "$OUT_ROOT/$split"
  head -n "$MAX_EXAMPLES" "$src" >"$dst"
  printf '%s\n' "$dst"
}

write_quality_sample() {  # <full requests> <split_dir>
  python - "$1" "$2" "$QUALITY_FRAC" "$QUALITY_SEED" <<'PY'
import json, random, sys
from pathlib import Path
src, split = Path(sys.argv[1]), Path(sys.argv[2])
frac, seed = float(sys.argv[3]), int(sys.argv[4])
lines = [ln for ln in src.read_text().splitlines() if ln.strip()]
k = max(1, int(round(len(lines) * frac)))
picked = random.Random(seed).sample(lines, k)
ids = [json.loads(ln)["prompt_id"] for ln in picked]
(split / "quality_requests.jsonl").write_text("".join(ln + "\n" for ln in picked))
(split / "quality_ids.txt").write_text("".join(i + "\n" for i in ids))
print(f"quality sample {k}/{len(lines)} seed {seed}", flush=True)
PY
}

ensure_qref() {  # filter an existing full reference, or build one for the sample only
  local qref="$1" qreqs="$2" have want
  if [ -s "$qref" ]; then
    have=$(wc -l <"$qref")
    want=$(wc -l <"$split_dir/quality_ids.txt")
    [ "$have" = "$want" ] && return 0
    rm -f "$qref"
  fi
  if [ -s "$ref" ]; then
    python - "$ref" "$split_dir/quality_ids.txt" "$qref" <<'PY'
import json, sys
from pathlib import Path
ref, ids_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
ids = set(ids_path.read_text().split())
rows = [ln for ln in ref.read_text().splitlines() if ln.strip() and json.loads(ln)["prompt_id"] in ids]
if len(rows) != len(ids):
    raise SystemExit(f"reference has {len(rows)} of {len(ids)} sampled ids")
out.write_text("".join(ln + "\n" for ln in rows))
PY
    return 0
  fi
  unset KVMIX_SELECTOR
  serve_quality "qref_${split}" --kv-cache-dtype auto || return 1
  python -m eval.reference --base-url "$BASE_URL" --model-name "$SERVED_NAME" \
    --requests "$qreqs" --out "$qref" --top-k "$TOPK" --concurrency 1
  stop_server
}

perf_complete() {  # <perf dir> <full requests>
  local dir="$1" reqs="$2" have want
  [ -s "$dir/perf.json" ] && [ -s "$dir/requests.jsonl" ] || return 1
  have=$(wc -l <"$dir/requests.jsonl")
  want=$(wc -l <"$reqs")
  [ "$have" -ge "$want" ]
}

run_perf_arm() {  # <arm_dir> <system> <requests>
  local arm_dir="$1" system="$2" reqs="$3" c
  mkdir -p "$arm_dir/perf"
  for c in $PERF_C; do
    perf_complete "$arm_dir/perf/c${c}" "$reqs" && continue
    if ! python -m eval.run --run-id "c${c}" --system "$system" \
        --base-url "$BASE_URL" --model-name "$SERVED_NAME" \
        --requests "$reqs" --concurrency "$c" --out-dir "$arm_dir/perf"; then
      echo "does_not_fit" >"$arm_dir/perf/c${c}.status"
      curl -sf "$BASE_URL/health" >/dev/null || return 1
    fi
  done
}

for split in $SPLITS; do
  reqs="$(requests_for "$split")"
  split_dir="$OUT_ROOT/$split"
  ref="$split_dir/reference.jsonl"
  qref="$split_dir/quality_reference.jsonl"
  mkdir -p "$split_dir"
  write_quality_sample "$reqs" "$split_dir"
  qreqs="$split_dir/quality_requests.jsonl"
  unset KVMIX_SELECTOR
  ensure_qref "$qref" "$qreqs" || exit 1
  if [ ! -e "$split_dir/native_auto/DONE" ]; then
    mkdir -p "$split_dir/native_auto"
    serve_perf "pref_${split}" --kv-cache-dtype auto || {
      echo "does_not_fit" >"$split_dir/native_auto.serve.status"
      exit 1
    }
    run_perf_arm "$split_dir/native_auto" native_auto "$reqs" || { stop_server; exit 1; }
    stop_server
    touch "$split_dir/native_auto/DONE"
  fi
  for spec in $BUDGETS; do
    IFS=: read -r target hi lo <<<"$spec"
    frac="$(python -c "from kvmix.policy import hi_frac_for_budget as f; print(f($target, $hi, $lo))")"
    arm="zipcache_b${target}"
    arm_dir="$split_dir/$arm"
    [ -e "$arm_dir/DONE" ] && continue
    mkdir -p "$arm_dir"
    kvmix_env zipcache "$hi" "$lo" "$frac" "$arm_dir/kvstats.jsonl" ""
    rm -rf "$arm_dir/quality"
    serve_quality "q_${split}_${arm}" --kv-cache-dtype auto || exit 1
    python -m eval.quality.score --base-url "$BASE_URL" --model-name "$SERVED_NAME" \
      --reference "$qref" --out-dir "$arm_dir/quality" --top-k "$TOPK" --concurrency 1
    stop_server
    serve_perf "p_${split}_${arm}" --kv-cache-dtype auto || {
      echo "does_not_fit" >"$arm_dir.serve.status"
      exit 1
    }
    run_perf_arm "$arm_dir" "$arm" "$reqs" || { stop_server; exit 1; }
    stop_server
    touch "$arm_dir/DONE"
  done
done

OUT_ROOT="$OUT_ROOT" python - <<'PY'
import json, os
from pathlib import Path

root = Path(os.environ["OUT_ROOT"])
lines = ["| split | arm | tok/s c1 | TPOT c1 ms | tok/s c4 | dNLL | top-1 | KL |",
         "|---|---|---|---|---|---|---|---|"]

def perf(arm: Path, c: int) -> str:
    path = arm / "perf" / f"c{c}" / "perf.json"
    if not path.exists():
        status = arm / "perf" / f"c{c}.status"
        return status.read_text().strip() if status.exists() else "-"
    row = json.loads(path.read_text())["perf"]
    return f"{row['tokens_per_s']:.2f}" if c == 4 else f"{row['tokens_per_s']:.2f} | {row['tpot_p50_ms']:.1f}"

for split in sorted(p for p in root.iterdir() if p.is_dir()):
    for arm in sorted(p for p in split.iterdir() if p.is_dir() and (p / "DONE").exists()):
        c1 = perf(arm, 1)
        tok_s, tpot = (c1.split(" | ") + ["-"])[:2] if " | " in c1 else (c1, "-")
        qpath = arm / "quality" / "quality.jsonl"
        ids_path = split / "quality_ids.txt"
        if qpath.exists():
            from eval.quality.teacher_forced import SequenceQuality, summarize_quality
            ids = set(ids_path.read_text().split()) if ids_path.exists() else None
            rows = [SequenceQuality.model_validate_json(ln) for ln in qpath.read_text().splitlines() if ln.strip()]
            if ids is not None:
                rows = [r for r in rows if r.prompt_id in ids]
            if rows:
                s = summarize_quality(rows)
                dnl, top1, kl = f"{s.mean_delta_nll:.4f}", f"{s.mean_top1_agreement:.3f}", f"{s.mean_kl:.4f} n={s.n_sequences}"
            else:
                dnl, top1, kl = "-", "-", "-"
        else:
            dnl, top1, kl = "-", "-", "-"
        lines.append(f"| {split.name} | {arm.name} | {tok_s} | {tpot} | {perf(arm, 4)} | {dnl} | {top1} | {kl} |")

text = "\n".join(lines) + "\n"
(root / "summary.md").write_text(text)
print(text, end="")
PY
