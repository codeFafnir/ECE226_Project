# Handoff: ABR-MoE inside vLLM, SPEED-Bench on JupyterHub A6000

Paste this file at the start of a new session. It is the full state as of the end of the Mac-side build.

## Current experiment: attention-guided mixed-precision KV cache (Marco-Nano, vLLM, A6000)

Expert movement (ABR) is deferred; everything below the "Deferred" heading describes it and uses `bench/hub/lib_abr.sh`.
Plan file (do not edit): `/Users/raghu/.cursor/plans/abr_freetoken_marco_restructure_f28aa298.plan.md`.

Model `AIDC-AI/Marco-Nano-Instruct` in BF16, served by vLLM. The BF16-KV server is the quality reference. Arms: native vLLM KV dtypes, plus a plugin (`kvmix_vllm`, enabled by `KVMIX_SELECTOR`) that fake-quantizes the BF16 paged cache in place. A block leaves the BF16 sink/window, is quantized to the hi or lo tier by a selector (`zipcache` normalized probe attention, `h2o`, `keynorm`, `random`, `window`, `uniform`), and hi blocks are demoted to lo when the top-`hi_frac` set shrinks. The quantizer is a random-Hadamard asymmetric per-(token, head) min-max quantizer. Memory is accounted analytically from the logged tier counts.

Hub steps (all under `source bench/hub/env.sh`; reinstall once so the new entry point exists: `uv pip install -e . --no-deps --no-build-isolation`):

1. `bash bench/hub/run_logged.sh gate bash bench/hub/gate_kv.sh`: download, API dump to `bench/results/kv/gate/vllm_api.md`, data, and `status.tsv` (which KV dtypes start on sm_86, and whether the plugin loads). Reconcile `kvmix_vllm/hook.py` with the dump before continuing.
2. `bash bench/hub/run_logged.sh native bash bench/hub/run_native.sh`: reference and native arms (`NATIVE="..."` to restrict to the dtypes that passed).
3. `bash bench/hub/run_logged.sh sens bash bench/hub/run_sensitivity.sh`: per-layer sensitivity and the native INT4 arm that keeps the 4 most sensitive layers in BF16.
4. `bash bench/hub/run_logged.sh kvmix bash bench/hub/run_kvmix.sh`: H0 arm first (`kvmix_uniform4` must match `native_int4_per_token_head`), then 6 selectors x budgets 2.5, 3.0 (INT4/INT2) and 4.5 (INT8/INT4) mean code bits.
5. Copy `bench/results/kv` to the Mac and run `python -m eval.kvmix_report --kv-dir <dir> --budgets 2.5 3.0 4.5 --out-dir <out>` (writes `summary.md`, `summary.json`, plots).

Code map: `kvmix/quant.py` (quantizer), `kvmix/policy.py` (selectors, budget math), `kvmix/engine.py` (probe saliency and in-place tiering on a `[2, NB, bs, H, D]` cache), `kvmix_vllm/hook.py` (vLLM adapter; all version-specific access is here), `eval/datasets/longctx.py`, `eval/longref.py`, `eval/niah.py`, `eval/layer_sensitivity.py`, `eval/kvmix_report.py`.

Verified on CPU: quantizer, selectors, saliency, engine, adapter against a fake forward context, data builders, report (`pytest -q`: 83 passed, 1 skipped). Not verified: everything that touches real vLLM (the hook's class path, forward-context and metadata field names, cache layout), the Marco-Nano download, and every number.

## Deferred: ABR-MoE inside vLLM

### Goal

Run a real SPEED-Bench workload on a JupyterHub RTX A6000 (48 GB, sm_86, terminal only, no root, internet OK) and compare:

- R1: vLLM serving `Qwen/Qwen3-30B-A3B-FP8`, fully GPU-resident.
- R2: vLLM serving BF16 `Qwen/Qwen3-30B-A3B` with `--cpu-offload-gb`. Also the quality reference.
- ABR-MoE served inside vLLM through the out-of-tree quantization plugin `abrmoe` (policies: `abr`, `lru_fixed`, `hobbit`, `static` rung 1).

Metrics: TTFT/TPOT/tokens-per-second (perf), and teacher-forced quality against the BF16 reference (NLL delta, top-1 agreement, top-K approximate KL), across GPU memory budgets, concurrencies and SPEED-Bench splits.

Plan file (do not edit): `/Users/raghu/.cursor/plans/abr-moe_vllm_speed-bench_30ba8f93.plan.md`.
Todo ids: p0-probe-install, p1-fix-bugs, p2-eval-harness, p3-vllm-baselines, p4-quantize-real, p5-kernels, p6-vllm-plugin, p7-full-matrix, p8-retrospective.

Project root on Mac: `/Users/raghu/coding/ECE226/ECE226_Project`. On the hub it was cloned to `~/ECE226_Project`.

## Status by phase

| Phase | Status |
|---|---|
| P1 bug fixes | done, CPU-tested |
| P2 eval harness | done, tested only against a fake vLLM server |
| P3 baseline scripts | written, never run |
| P4 quantization pipeline | CPU-tested on a tiny model; real-model run not done |
| P5 kernels | torch path tested; Triton written, never run on GPU |
| P6 runtime + plugin | runtime CPU-tested; `plugin.py` never imported against real vLLM |
| P7 matrix scripts, aggregate, plots | written; aggregate and plots tested on synthetic data; matrix never run |
| P8 retrospective | written (`docs/retrospective.md`); must be updated with real numbers |

Local tests: `pytest -q` gives 52 passed, 1 skipped (Triton parity, needs GPU).
No real SPEED-Bench or vLLM number exists yet.

## Hub progress so far (the only hub steps attempted)

1. `bash bench/hub/probe.sh` ran. Output: NVIDIA RTX A6000, driver 615.71.09, 49140 MiB, compute cap 8.6, 251 GB RAM, 1 CPU core shown. Home `/home/jovyan` is 100 GB with only 6.3 GB free (94% used). The `/` overlay has 484 GB free (3.0 TB, 84% used).
2. `setup.sh` failed twice:
   - No space left on device while extracting `triton` into `~/.cache/uv`. Cause: uv cache and venv were on the full home disk.
   - Network timeout downloading `nvidia-cusparselt-cu13` (uv default HTTP timeout 30 s).
3. Then `Permission denied: '/venvs'`: `$BIG` was empty in a fresh shell, so `$BIG/venvs/abr` expanded to `/venvs/abr`.
4. vLLM 0.34.0 resolved to torch 2.14.0 with `cu13` wheels. It is unchecked whether the driver supports CUDA 13 (run `nvidia-smi | head -4` and look at `CUDA Version`). If it shows 12.x, install with `uv pip install vllm --torch-backend=cu126` (or cu128, at or below the driver CUDA version) or `torch.cuda.is_available()` will be False.

Install is still not complete. Next action is step A below.

## Environment setup on the hub (do this first in every terminal)

All big files go on the overlay disk, not home. Anything on the overlay may vanish if the pod restarts, so keep source and small outputs in home and treat bank, models and venv as rebuildable.

```bash
cd ~/ECE226_Project && git pull && source bench/hub/env.sh
echo $BIG        # must print /tmp/<user>
```

Run any long step as `bash bench/hub/run_logged.sh <name> <cmd>` (detached, log in `~/hublogs/latest.log`, memory in `latest.log.mem`, exit code and OOM hint at the end); vLLM server logs go to `~/hublogs/server/`. After a crash run `bash bench/hub/diag.sh`.

`env.sh` also moves the vLLM, Triton and inductor caches off home and sets single-thread BLAS. Servers start with `nohup` so a dropped terminal does not kill them; run long jobs (download, quantize, matrix) under `nohup ... &` or `tmux`.
If `/tmp` is not writable, find another: `for d in /tmp /scratch /data /mnt /workspace /var/tmp; do [ -w $d ] && echo $d; done`, then edit `BIG=`.

## Steps to run on the hub, in order

Run each; stop at the gate and fix before continuing.

**A. Install**
```bash
source bench/hub/env.sh
deactivate 2>/dev/null
cd ~/ECE226_Project
rm -rf $BIG/venvs/abr
bash bench/hub/setup.sh $BIG/venvs/abr
source $BIG/venvs/abr/bin/activate
```
Gate: prints `torch ... cuda ... avail True`, `vllm <ver>`, `FusedMoEMethodBase importable`.
If one wheel times out again: `for i in 1 2 3; do uv pip install vllm && break; done`.
Optionally delete the old home venv (`echo $VIRTUAL_ENV` shows its path) to free home space.

**B. Download models (about 120 GB)**
```bash
nohup bash bench/hub/download.sh Qwen/Qwen3-30B-A3B-FP8 > ~/dl_fp8.log 2>&1 &    # ~31 GB, enough for step D
# when done: same with Qwen/Qwen3-30B-A3B (~61 GB)
```
One model per run, resumable; re-run the same command after a crash. Needs `HF_HOME` set (the script refuses otherwise and checks at least 70 GB free).

**C. Dump the installed vLLM API**
```bash
python bench/hub/dump_vllm_api.py
```
Writes `docs/vllm_api_notes.md` (sources of `FusedMoEMethodBase`, `QuantizationConfig`, `register_quantization_config`, `FusedMoE.__init__` signature, `FusedMoE.weight_loader`, `Qwen3MoeModel.load_weights`). Reconcile `abrmoe_vllm/plugin.py` against it before step I. Paste the relevant parts into the new session.

**D. FP8 smoke serve**
```bash
source bench/hub/lib.sh
start_server smoke "$FP8" --gpu-memory-utilization 0.85 --max-model-len 4096 && echo UP
curl -s localhost:8100/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"m","prompt":"The capital of France is","max_tokens":16}'
stop_server
```
Gate: `UP` and sensible text. On failure: `tail -80 ~/hublogs/server/smoke.log`.

**E. Prepare SPEED-Bench requests**
Get NVIDIA's SPEED-Bench `prepare_data.py` (check its README; repo location unconfirmed), run it for configs `qualitative`, `throughput_1k`, `throughput_8k` into a data dir, then:
```bash
export REQ_DIR=~/speedbench_reqs; mkdir -p $REQ_DIR
python -m eval.datasets.prepare_requests --help
for cfg in qualitative throughput_1k throughput_8k; do
  python -m eval.datasets.prepare_requests --data-dir ~/speedbench_data --config $cfg \
    --max-examples 200 --seed 0 --tokenizer Qwen/Qwen3-30B-A3B --out $REQ_DIR/$cfg.jsonl
done
wc -l $REQ_DIR/*.jsonl
```
Known unknown: the real column format of `prepare_data.py` output. The loader (`eval/datasets/speedbench.py`) takes the first turn only, raises on masked rows and on unexpected columns instead of guessing. If it raises, paste the error and one raw row.

**F. Baselines and BF16 reference**
Dry run first:
```bash
BUDGETS=32 CONCURRENCY=1 SPLITS=qualitative bash bench/hub/run_baselines.sh 2>&1 | tee ~/baselines_dry.log
```
Then full:
```bash
BUDGETS="16 24 32" CONCURRENCY="1 4 16" bash bench/hub/run_baselines.sh 2>&1 | tee ~/baselines.log
```
Gate: `$RESULTS/reference/reference.jsonl` non-empty; `$RESULTS/r1_vllm_fp8_b32_quality/quality.json` exists. `*.status` files containing `does_not_fit` are valid results (budget too small).
Resumable: reruns skip finished request ids.

**G. Quantize the real model (long, resumable per layer)**
```bash
bash bench/hub/quantize.sh 2>&1 | tee ~/quantize.log
```
Runs: calibration pipeline (128 sequences x 2048, group size 128, input block 256, expert chunk 16, seq chunk 4), per-rung wikitext2 perplexity, gate, writes `$RESULTS/abr_base_config.json`, builds the derived checkpoint at `$DERIVED_DIR`.
Gate: `P4 GATE PASS` (ppl rung1 >= rung2 >= rung3 and rung3 / BF16 < 1.05). On fail: paste `$RESULTS/ppl_by_rung.json`; retune `PLANE_CLIPS` in `abrmoe/quant/expert_planes.py`.
Possible OOM or slowness: reduce `--expert-chunk` / `--seq-chunk` in `quantize.sh`. Possible failure: `config_from_hf_dict` on the real `config.json` (rope_theta field).

**H. Kernels**
```bash
bash bench/hub/kernels.sh
```
Gate: `test_triton_matches_torch` passes (not skipped) and `$RESULTS/kernel_bench.json` is written. If Triton parity fails, fix `abrmoe/kernels/dequant.py::_dequant_plane`; the runtime falls back to the torch path only when Triton is unavailable, not when it is wrong.

**I. Plugin smoke (expect first real failure here)**
```bash
source bench/hub/lib.sh; source bench/hub/serve_abr.sh
export REQ_DIR BANK_DIR DERIVED_DIR
start_abr smoke_abr 24 abr 1 && echo UP || tail -80 $LOG_DIR/smoke_abr.log
curl -s localhost:8100/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"m","prompt":"The capital of France is","max_tokens":16}'
stop_server
```
Paste `tail -80 ~/hublogs/server/smoke_abr.log` on failure.

**J. P6 gates**
```bash
bash bench/hub/p6_gate.sh 2>&1 | tee ~/p6.log
```
Gate 1: static rung 3 through vLLM, requires top-1 agreement >= 0.85 and |mean ΔNLL| <= 0.10 vs BF16 reference (budget `GATE_BUDGET`, default 38 GB). Gate 2: ABR soak at `SOAK_BUDGET` (default 16 GB), concurrency 16, 15 min cap; requires server alive, rung histogram sum 48 x 128, steps > 0, fetches > 0.

**K. Full matrix**
```bash
bash bench/hub/run_matrix.sh 2>&1 | tee ~/matrix.log
```
Runs baselines, ABR systems, `eval.aggregate` to `$RESULTS/aggregate.json`, and `eval.plots` per split and concurrency into `$RESULTS/plots`.

**L. Collect results**
```bash
cd $BIG && tar czf ~/results.tgz results/aggregate.json results/plots results/ppl_by_rung.json \
  results/kernel_bench.json results/abr_stats results/*_quality/quality.json results/p6_gate
```
Then update `docs/retrospective.md` with real numbers and move todos to completed only for phases that actually passed on the hub.

## Code map (what lives where)

Quantization and bank (`abrmoe/quant/`):
- `gptq.py`: canonical batched GPTQ, `quantize_weight_2bit_batched(weight, hessian, group_size, clip)`.
- `expert_planes.py`: `build_batched_planes`, `PLANE_CLIPS = (0.7, 0.4, 0.3)`, `dequant_prefix_batched`.
- `layout.py`: per (expert, plane) row layout: gu_packed | dn_packed | gu_scales(f16) | dn_scales | gu_zeros(u8) | dn_zeros, 16-byte aligned.
- `bank.py`: `PlaneBank` (`plane_{p}.bin` memmaps, `meta.json`, `epsilon.pt`, `starved.pt`, `done_layers.json`), `layer_signs`.
- `calibrate.py`, `pipeline.py` (layer-wise quantization, CLI), `eval_ppl.py` (per-rung perplexity, CLI), `hadamard.py`.
- `abrmoe/model/loader.py`: `CheckpointReader`, layer-wise loading (the BF16 model, about 61 GB, does not fit 48 GB).

Kernels: `abrmoe/kernels/dequant.py` (torch and Triton), `nested_moe.py` (rotated MoE reference).

Serving (`abrmoe_vllm/`):
- `runtime.py`: `AbrConfig`, `AbrRuntime` (P0 pinned for all experts, P1/P2 slot pools, controller between steps).
- `plugin.py`: `AbrQuantConfig` registered as `abrmoe`, `AbrMoEMethod`. Never imported against real vLLM.
- `routing.py`: routing helpers for different `apply` conventions.
- `make_checkpoint.py`: derived checkpoint (non-expert tensors plus `quantization_config`).
- `slots.py`: budget to P1/P2 slot counts. Entry point `vllm.general_plugins: abrmoe = abrmoe_vllm:register` in `pyproject.toml`.
- Runtime overrides via env `ABRMOE_OVERRIDES` (JSON merged over the checkpoint's `quantization_config`).

Eval (`eval/`): `datasets/{speedbench,prepare_requests,schema}.py`, `perf/loadgen.py`, `quality/{teacher_forced,remote,score}.py`, `reference.py`, `run.py`, `aggregate.py`, `plots.py`.

Hub scripts (`bench/hub/`): `probe.sh`, `setup.sh`, `download.sh`, `dump_vllm_api.py`, `lib.sh` (helpers: `start_server`, `stop_server`, `util_for_budget`, `snapshot_dir`, `eval_system`), `run_baselines.sh`, `quantize.sh`, `kernels.sh`, `bench_kernels.py`, `serve_abr.sh` (`start_abr`), `run_abr.sh`, `p6_gate.sh`, `run_matrix.sh`.

Run id naming (aggregate depends on it): perf dirs `{system}_b{budget}_{split}_c{concurrency}`, quality dirs `{system}_b{budget}_quality`.
Systems: `r2_bf16_offload`, `r1_vllm_fp8`, `abr_abr`, `abr_lru_fixed`, `abr_hobbit`, `abr_static1`.

## Key technical facts

- ABR-MoE: nested 2-bit residual planes P0/P1/P2 (rungs 1..3), Hadamard-rotated input dimension. P0 of every expert is always GPU-resident (about 1.3 MB per expert row, about 8 GB total). P1/P2 are budgeted slot pools filled from a memmapped host bank. Controller: Lyapunov drift-plus-penalty.
- Down-proj input must be Hadamard-rotated between the two GEMMs, so vLLM `fused_experts` cannot be used; MoE compute is a per-expert torch loop (low decode throughput expected).
- Derived checkpoint has no expert tensors; `AbrMoEMethod.create_weights` registers no parameters. This depends on vLLM's loader not requiring expert parameters.
- Qwen3-30B-A3B: 48 layers, 128 experts, top-8, hidden 2048, moe_intermediate 768. Per-expert tensor names `model.layers.{i}.mlp.experts.{e}.{gate,up,down}_proj.weight`.
- `enforce_eager` is required for ABR serving; baselines use vLLM defaults (favours them on speed).
- Quality: first turn of each SPEED-Bench prompt, same token ids sent to every system (Qwen3 chat template, `enable_thinking=False`), continuation generated greedily by FP8, BF16 reference distributions from layer-wise teacher forcing (`eval/reference_bf16.py`), each system scored on the same tokens via `prompt_logprobs`.
- GPTQ finding: plain GPTQ on residual planes barely improved on plane 0 (eps 0.139/0.129/0.117); per-plane grid clip gives 0.091/0.025/0.0067 on a synthetic test. Tuned on Gaussian weights only; real-model ppl gate decides.

## Known risks, most likely failure points first

1. `plugin.py` vs installed vLLM (0.34.0): `FusedMoEMethodBase.apply` calling convention, `get_quant_method` for non-MoE layers, `FusedMoE` internals assuming `w13_weight`, strict "all params loaded" checks, vLLM's memory-profiling dummy run activating all experts.
2. CUDA 13 wheels vs driver (see Hub progress item 4).
3. Real SPEED-Bench column format.
4. `config_from_hf_dict` on the real `config.json`.
5. P0 plus non-expert weights (about 11 GB) set the budget floor; the 16 GB budget leaves little for KV and P1/P2 slots. Adjust `NONEXPERT_GB`, `KV_RESERVE_GB`, `P1_FRAC` env vars (defaults 3.5, 3, 0.6) if `start_abr` reports too few slots or vLLM reports no KV memory.
6. Only 1 CPU core visible: quantization CPU-side steps and the torch-loop MoE may be slow.
7. Overlay disk is ephemeral; home has only 6.3 GB free.
8. Pod RAM is 32 GB (the OOM-kill limit; `free -g` shows host RAM). `lib.sh` derives `OFFLOAD_MAX_GB = pod RAM - HOST_RESERVE_GB (12)`: R2 budgets needing more pinned offload than that are written as `does_not_fit` (all of 16/24/32 GB). The BF16 reference uses no BF16 server: `eval.continuations` gets greedy continuations from FP8, then `eval.reference_bf16` teacher-forces them layer-wise in BF16 (one layer on GPU, zero pinned host RAM; `REF_SEQS_PER_PASS` sequences per 48-layer pass, resumable per pass). Continuations come from FP8, not BF16; the scored distributions are BF16. Report this limit in the retrospective.

## Rules for the next session

- Do not mark hub-bound todos completed unless the corresponding gate printed PASS on the hub.
- Do not edit the plan file.
- Final reporting must separate "implemented and CPU-verified" from "verified on the hub".
- User style: minimal diffs, no defaults on function parameters, strict typing, shell commands prefixed with `rtk` locally (not needed on the hub).
