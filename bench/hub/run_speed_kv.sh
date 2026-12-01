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
QUALITY_FRAC="${QUALITY_FRAC:-0.2}"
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

# write_quality_sample <split_dir> <full requests jsonl>
# Seed 0, so every arm and every rerun scores the same prompt ids. Perf keeps the full file.
write_quality_sample() {
  local split_dir="$1" reqs="$2"
  QUALITY_FRAC="$QUALITY_FRAC" python - "$split_dir" "$reqs" <<'PY'
import json, os, random, sys
from pathlib import Path

split_dir, reqs = Path(sys.argv[1]), Path(sys.argv[2])
frac = float(os.environ["QUALITY_FRAC"])
rows = [json.loads(line) for line in reqs.read_text().splitlines() if line.strip()]
k = max(1, round(frac * len(rows))) if rows else 0
picked = random.Random(0).sample(rows, k)
(split_dir / "quality_ids.txt").write_text("".join(row["prompt_id"] + "\n" for row in picked))
(split_dir / "quality_requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in picked))
print(f"{split_dir.name}: quality sample {k}/{len(rows)}", flush=True)
PY
}

# ensure_quality_reference <split_dir>
# Filters an existing full reference when one is already on disk. Prints NEED_GPU when rows are missing.
ensure_quality_reference() {
  python - "$1" <<'PY'
import json, sys
from pathlib import Path

split_dir = Path(sys.argv[1])
ids = [line.strip() for line in (split_dir / "quality_ids.txt").read_text().splitlines() if line.strip()]
want = set(ids)

def load(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

have = {str(row["prompt_id"]): row for row in load(split_dir / "quality_reference.jsonl")}
for row in load(split_dir / "reference.jsonl"):
    pid = str(row["prompt_id"])
    if pid in want and pid not in have:
        have[pid] = row
ordered = [have[pid] for pid in ids if pid in have]
(split_dir / "quality_reference.jsonl").write_text("".join(json.dumps(row) + "\n" for row in ordered))
print("READY" if len(ordered) == len(ids) else "NEED_GPU", flush=True)
PY
}

# keep_sampled_quality <arm_dir> <ids file>
# Drops rows outside the sample so a partial full-set score does not enter the mean.
keep_sampled_quality() {
  python - "$1" "$2" <<'PY'
import json, sys
from pathlib import Path

arm_dir, ids_path = Path(sys.argv[1]), Path(sys.argv[2])
seq = arm_dir / "quality" / "quality.jsonl"
if not seq.is_file():
    raise SystemExit(0)
ids = {line.strip() for line in ids_path.read_text().splitlines() if line.strip()}
kept = [line for line in seq.read_text().splitlines() if line.strip() and json.loads(line)["prompt_id"] in ids]
seq.write_text("".join(line + "\n" for line in kept))
PY
}

run_perf_arm() {  # <arm_dir> <system> <requests>
  local arm_dir="$1" system="$2" reqs="$3" c
  mkdir -p "$arm_dir/perf"
  for c in $PERF_C; do
    [ -s "$arm_dir/perf/c${c}/perf.json" ] && continue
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
  qreqs="$split_dir/quality_requests.jsonl"
  qref="$split_dir/quality_reference.jsonl"
  mkdir -p "$split_dir"
  write_quality_sample "$split_dir" "$reqs"
  unset KVMIX_SELECTOR
  if [ "$(ensure_quality_reference "$split_dir")" = "NEED_GPU" ]; then
    serve_quality "ref_${split}" --kv-cache-dtype auto || exit 1
    python -m eval.reference --base-url "$BASE_URL" --model-name "$SERVED_NAME" \
      --requests "$qreqs" --out "$qref" --top-k "$TOPK" --concurrency 1
    stop_server
  fi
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
    keep_sampled_quality "$arm_dir" "$split_dir/quality_ids.txt"
    kvmix_env zipcache "$hi" "$lo" "$frac" "$arm_dir/kvstats.jsonl" ""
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
lines = ["| split | arm | tok/s c1 | TPOT c1 ms | tok/s c4 | dNLL | top-1 | KL | n |",
         "|---|---|---|---|---|---|---|---|---|"]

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
        qpath = arm / "quality" / "quality.json"
        if qpath.exists():
            overall = json.loads(qpath.read_text())["overall"]
            dnl, top1, kl = f"{overall['mean_delta_nll']:.4f}", f"{overall['mean_top1_agreement']:.3f}", f"{overall['mean_kl']:.4f}"
            n = str(overall["n_sequences"])
        else:
            dnl, top1, kl, n = "-", "-", "-", "-"
        lines.append(f"| {split.name} | {arm.name} | {tok_s} | {tpot} | {perf(arm, 4)} | {dnl} | {top1} | {kl} | {n} |")

text = "\n".join(lines) + "\n"
(root / "summary.md").write_text(text)
print(text, end="")
PY
