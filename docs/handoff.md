# Handoff: mixed KV on Marco-Nano, vLLM, g6.2xlarge

Paste this file at the start of a new session. ABR expert offload is blocked until `eval.kvmix_report` has run on the GPU.

## Goal

Serve `AIDC-AI/Marco-Nano-Instruct` with vLLM on the CSE291 EC2 box and finish the mixed-KV experiment before any expert offload.

Marco-Nano is Qwen3-MoE architecture: 8B total, 0.6B active, 28 layers, 232 experts, top-8, hidden 1024, 16 query heads, 8 KV heads, head dim 128. BF16 weights are about 16 GB, so they fit the L4 (24 GB) with KV left over. No CPU offload. No Qwen3-30B download.

Box: `i-035e789cad43ca158`, us-west-2, L4 24 GB, 8 vCPU, 32 GiB RAM, data disk `/data`. The box does not rsync a working tree. `bench/hub/launch_l4.sh` starts the instance and `git clone --branch raghu` from `https://github.com/codeFafnir/ECE226_Project.git` into `/data/ECE226_Project`, then nohups `bench/hub/remote_boot.sh`. One `vllm serve` at a time. The CSE291 server is killed first.

Project root on the Mac: `/Users/raghu/coding/ECE226/ECE226_Project` (branch `raghu`). On the box: `/data/ECE226_Project` at the same branch. Push to `origin/raghu` before launching, or the box runs the previous commit.

Do not edit `/Users/raghu/.cursor/plans/abr-moe_vllm_speed-bench_30ba8f93.plan.md`.

## What to install

`bench/hub/setup.sh` installs three top-level things:

- `vllm`, with `--torch-backend=cu128` when `nvidia-smi` reports CUDA 12.x. The CUDA wheels it pulls are required. Do not pass `--no-deps` to vLLM and do not uninstall `nvidia-*`.
- this repo, `uv pip install -e . --no-deps` (vLLM already provides torch, transformers, safetensors, pydantic, numpy, httpx).
- `datasets` (the only extra import: `eval/datasets/longctx.py`).

Not on the GPU box: pytest, matplotlib (install matplotlib only right before `eval.kvmix_report`), the ABR quant stack. The install gate is `torch.cuda.is_available()` and `import kvmix_vllm`. It does not import `FusedMoEMethodBase`.

## Environment

```bash
cd /data/ECE226_Project && source bench/hub/env.sh
echo $BIG        # /data/abr when /data is writable
source $BIG/venvs/kv/bin/activate
```

`env.sh` puts the venv, HF cache, and results on `/data/abr` (NVMe `/mnt/nvme/abr` if `/data` is missing, else `/tmp/$USER`).

## Steps, in order

Stop at the first failure. Do not continue to ABR.

The box path is one command from the Mac. It clones `raghu`, installs, downloads Marco-Nano, builds SPEED-Bench (`qualitative`, `throughput_1k`, `throughput_8k`), runs a 20-prompt smoke, then the full mixed-KV vs uncompressed-KV comparison.

```bash
bash bench/hub/launch_l4.sh
```

Log on the box: `/data/abr/remote_boot.log`. Result table: `$KV_DIR/speed/summary.md`. A smoke failure stops the job before the full run. `throughput_16k` and `throughput_32k` are not built.

Manual steps below are the same phases, if you are already on the box on branch `raghu`.

**A. Install**

```bash
source bench/hub/env.sh
deactivate 2>/dev/null || true
cd /data/ECE226_Project
rm -rf $BIG/venvs/kv
bash bench/hub/setup.sh $BIG/venvs/kv
source $BIG/venvs/kv/bin/activate
```

Gate: `avail True` and `kvmix_vllm importable`.

**B. API dump and smoke**

```bash
source bench/hub/env.sh && source bench/hub/lib.sh
bash bench/hub/download.sh "$MODEL"
python bench/hub/dump_vllm_api.py --out $KV_DIR/gate/vllm_api.md
```

`download.sh` refuses unless `HF_HOME` has 20 GB free. It downloads only `AIDC-AI/Marco-Nano-Instruct`.

Then `bash bench/hub/gate_kv.sh`. The first real serve is inside that script. If vLLM rejects the `architectures` field in the model `config.json`, stop and paste `tail -80 $LOG_DIR/gate_*.log`. Do not switch the model to Qwen3-30B-A3B.

Gate: `$KV_DIR/gate/status.tsv` exists. A `FAIL` row is a result (that KV dtype does not start on this GPU). `plugin wrote no stats` means the plugin did not load.

**C. Native baselines, sensitivity, plugin sweep**

```bash
bash bench/hub/run_native.sh
bash bench/hub/run_sensitivity.sh
bash bench/hub/run_kvmix.sh
```

`run_native.sh` writes the BF16-KV reference to `$KV_DIR/reference.jsonl` (eager, `--max-num-batched-tokens 256`, prefix cache off, `--max-model-len 16384`). Each arm then scores quality at concurrency 1, runs NIAH, and measures perf at concurrency 1 and 8 on a separate default vLLM server. Plugin arms use window 128, sink 16, block size 16.

**D. Report**

```bash
uv pip install 'matplotlib>=3.8'
python -m eval.kvmix_report --kv-dir "$KV_DIR" --budgets 2.5 3.0 4.5 --out-dir "$KV_DIR/report"
```

Then put the GPU numbers into `docs/retrospective.md`. An arm is done only when its `DONE` file exists because the GPU run finished, not because the script exists.

## Knobs

- Quality concurrency 1. Perf concurrency 1 and 8. Do not go higher.
- `--gpu-memory-utilization 0.90`, `--max-model-len 16384`, `--block-size 16`. No `--cpu-offload-gb`.
- Long-doc source is `pg19` (`SOURCE=wikitext2` if that dataset is missing).

## Code map

- Policy and quant: `kvmix/`. vLLM hook: `kvmix_vllm/hook.py`, registered as the `kvmix` entry point. Inert unless `KVMIX_SELECTOR` is set.
- Eval: `eval/datasets/longctx.py`, `eval/longref.py`, `eval/niah.py`, `eval/quality/score.py`, `eval/run.py`, `eval/kvmix_report.py`.
- Runners: `bench/hub/lib.sh` (`serve_quality`, `serve_perf`, `kvmix_env`, `eval_arm`, `native_arm`), `gate_kv.sh`, `run_native.sh`, `run_sensitivity.sh`, `run_kvmix.sh`.

## ABR (blocked)

Do not run `run_baselines.sh`, `quantize.sh`, `run_abr.sh`, `p6_gate.sh`, or `run_matrix.sh` in this phase. Those source `bench/hub/lib_abr.sh` and still name `Qwen/Qwen3-30B-A3B`. When KV is done, point ABR at the same Marco-Nano checkpoint. Expert count is 232 and layers are 28, so the `48 * 128` soak check in `p6_gate.sh` is wrong for this model and has to be fixed first. Serving stays `vllm serve --quantization abrmoe`.

## Rules

- Do not mark a hub or GPU todo complete unless the gate printed PASS on the box.
- Keep "CPU-verified" and "ran on the g6 box" separate. Nothing in the mixed-KV table has run on a GPU yet.
- Shell commands on the Mac are prefixed with `rtk`. The box does not need that.
