# Retrospective: what is verified, what is not

Status tags: **CPU-verified** = covered by a passing test on the Mac CPU env (52 passed, 1 skipped).
**Hub-only** = code written, never executed against a GPU or vLLM; no claim of correctness.

## Mixed-KV experiment (Marco-Nano, vLLM, A6000)

### CPU-verified (`tests/test_kvmix*.py`, `tests/test_longctx.py`)

- Quantizer error shrinks with bits; shape and dtype preserved.
- Budget math: `hi_frac_for_budget`, stored-bit accounting including the 0.25-bit scale and zero-point.
- Selectors: top-`ceil(hi_frac * n)` per head, deterministic, sink and window never touched, hi count within budget; a strongly attended block stays hi under `zipcache`.
- Probe saliency equals ZipCache's normalized column mean (Eq. 8) on a hand-built attention matrix.
- Engine: with `uniform`, `hi_frac=1`, aged blocks equal `fake_quant(original, hi_bits)` exactly; sink and window blocks are bit-identical to the input.
- vLLM adapter against a fake forward context: env parsing, per-layer control file, request tracking (raises on lost state), stats lines, class patching.
- Long-document windows, NIAH needle placement and length, scored-tail split, report bootstrap CIs, realized-bit accounting, hypothesis checks.

### Hub-only (nothing below has run)

| Item | What is unverified |
|---|---|
| `kvmix_vllm/hook.py` against vLLM 0.34 | Attention class path, `get_forward_context().attn_metadata[layer_name]`, field names (`block_table`, `seq_lens`, `query_start_loc`), `layer.kv_cache` as list or tensor, `layer.impl.scale`, layout `[2, NB, bs, H, D]` on `TRITON_ATTN`, dummy-run behavior at startup |
| H0 fidelity | The plugin quantizer (uniform min-max after random Hadamard) is not vLLM's `int4_per_token_head` (which stores the zero-point in the scale mantissa); only the measured dNLL gap says whether the emulation is valid. INT2 is uniform here, vLLM's INT2 uses Lloyd-Max centroids |
| Native dtypes on sm_86 | `turboquant_*` and `fp8_per_token_head` may not start (Ampere FP8 store bug, [#50248](https://github.com/vllm-project/vllm/pull/50248)); `gate_kv.sh` records which do |
| Marco-Nano in vLLM, `prompt_logprobs` over 16k tokens, chunked prefill with `--max-num-batched-tokens 256` | never started |
| Data | `emozilla/pg19-test` column and availability unchecked (`SOURCE=wikitext2` is the alternative) |
| All hypotheses H0-H4 | not tested; `eval.kvmix_report` produces the verdicts mechanically from the arms |

### Design deviations from the plan, as built

- Tiering is not irreversible: a hi block is demoted to lo (re-quantized from its already quantized values) when it falls out of the top-`hi_frac` set, so early blocks stay hi while few blocks have aged. Hi count never exceeds `ceil(hi_frac * aged blocks)`; lo blocks are never promoted.
- The third budget is 4.5 mean code bits with INT8/INT4. Four bits with INT8/INT4 is degenerate (all INT4).
- Budgets count code bits; realized overall bits (BF16 sink and window, scale and zero-point included) come from the layer-0 tier counts in `kvstats.jsonl`.
- Every quality arm, including the BF16 reference, runs eager with 256-token prefill chunks and no prefix cache; native-dtype perf runs on a separate default server.
- Plugin arms use a fixed recent window of 128 tokens (effective 128 to 384 with chunking) and a 16-token sink.
- Quality arms run at concurrency 1; the plugin tracks at most 512 (layer, request) states and raises if it loses one.
- The plan's `native_int4_skip4` arm takes its layer list from the plugin's per-layer uniform-INT2 dNLL sweep (`run_sensitivity.sh`, 3 documents).
- The ABR expert-movement code, simulator, and `abrmoe_vllm` plugin are untouched; the vLLM entry point `abrmoe` was replaced by `kvmix`. The old hub scripts moved to `lib_abr.sh`.

## ABR-MoE (deferred)

### CPU-verified

| Claim | Evidence |
|---|---|
| KV `attention()` no longer crashes on stale length | `tests/test_p1_fixes.py` |
| `pools.rung` is derived from plane residency (no stored rung that can drift) | `tests/test_p1_fixes.py`, `tests/test_p6_runtime.py::test_rung_follows_residency_under_eviction` |
| Controller only offers the next plane | `tests/test_p1_fixes.py` |
| Hadamard activation transform matches the weight-side rotation | `tests/test_p1_fixes.py` |
| GPTQ (canonical: upper Cholesky of H^-1, grid from original weights) beats RTN on correlated Hessians; batched == single | `tests/test_p4_pipeline.py` |
| Plane row layout round-trips bit-exactly | `tests/test_p4_pipeline.py` |
| Layer-wise loader reproduces HF logits (< 1e-4) from per-expert checkpoint tensors | `tests/test_p4_pipeline.py` |
| Tiny end-to-end quantize -> bank -> perplexity: eps strictly decreasing per rung, rung 3 within 1% of BF16 ppl, quantization resumable | `tests/test_p4_pipeline.py` |
| Torch dequant of rows at mixed rungs equals the reference dequant | `tests/test_p5_kernels.py` |
| Runtime MoE output error shrinks with rung, measured vs BF16 experts on in-distribution activations | `tests/test_p6_runtime.py` |
| ABR controller upgrades hot experts under tight slots and respects slot capacity; static and lru_fixed policies behave as specified | `tests/test_p6_runtime.py` |
| Derived checkpoint contains no expert tensors and carries the AbrConfig | `tests/test_p6_runtime.py` |
| vLLM routing conventions (router logits vs topk ids/weights) resolve to the same routing | `tests/test_p6_runtime.py` |
| Budget -> slot-count planning is monotone and rejects infeasible budgets | `tests/test_p6_runtime.py` |
| Eval harness against a fake OpenAI/vLLM server: SSE streaming perf, resumable runs, teacher-forced quality (NLL delta, top-1, top-K KL), masked SPEED-Bench rows rejected | `tests/test_eval_real.py` |
| Aggregate joins perf and quality by (system, budget); budget plots render | `tests/test_aggregate_plots.py` |

### Measured quality of the planes (tiny model, CPU)

Per-matrix Hessian-weighted squared error (eps) for rungs 1/2/3 with the shipped quantizer is about 0.07 / 0.02 / 0.0075.
MoE-layer output relative error vs BF16 experts on in-distribution activations is about 0.59 / 0.28 / 0.16 at rungs 1/2/3 (tiny model, 1k calibration tokens per expert, so the generalization floor is high). These numbers say nothing about Qwen3-30B-A3B quality; the per-rung wikitext2 gate on the real model decides that.

### A design bug found and fixed during this work

Residual planes built with plain GPTQ barely improved over plane 0 on correlated Hessians: eps 0.139 / 0.129 / 0.117 for rungs 1/2/3 (synthetic, 16k samples, d=256), because GPTQ error feedback saturates the 4-level grid on the residual. Shrinking each plane's grid range (`PLANE_CLIPS = (0.7, 0.4, 0.3)`) gives 0.091 / 0.025 / 0.0067. RTN on every plane gives 0.208 / 0.022 / 0.0024, i.e. worse at rung 1, which is the rung most experts serve at under a tight budget. The clip schedule was tuned on Gaussian weights; real weights may prefer other values and the hub perplexity gate is the arbiter.

## Hub-only (not executed; do not treat as working)

| Item | What is missing |
|---|---|
| P0 install, FP8 smoke serve, `docs/vllm_api_notes.md` | `bench/hub/{probe,setup,download}.sh`, `dump_vllm_api.py` never run |
| Real SPEED-Bench data | Column format from the real `prepare_data.py` output is unconfirmed; the loader raises on unexpected columns instead of guessing |
| P3 baselines (R1 FP8, R2 BF16 offload) | `bench/hub/run_baselines.sh` never run; fit/no-fit per budget unknown |
| P4 on Qwen3-30B-A3B | Calibration, GPU GPTQ, bank size, and the per-rung wikitext2 gate (`bench/hub/quantize.sh`) never run |
| P5 Triton dequant | Kernel written; `test_triton_matches_torch` skipped on CPU; `bench/hub/kernels.sh` never run |
| P6 vLLM adapter (`abrmoe_vllm/plugin.py`) | Written from memory of the vLLM API and never imported against an installed vLLM. Unverified: `FusedMoEMethodBase.apply` calling convention, `get_quant_method` for non-MoE layers, loader behaviour when expert parameters are absent, `FusedMoE` internals that assume `w13_weight` exists, the memory-profiling dummy run touching every expert |
| P6 gates | `bench/hub/p6_gate.sh` (static rung 3 parity through vLLM; ABR soak) never run |
| P7 matrix | `bench/hub/run_matrix.sh` never run; no real number exists yet |

## Deviations from the plan, as built

- MoE compute is a per-expert torch loop, not vLLM `fused_experts`: the SwiGLU output must be Hadamard-rotated between the two GEMMs. Expect low decode throughput; this measures the policy's memory behaviour, not kernel-optimal speed.
- Host tier is a memmap of the bank (OS page cache), not pinned memory; copies run between engine steps on the default stream, not a copy stream.
- Plane 0 of every expert is permanently GPU-resident (about 1.3 MB per expert row, ~8 GB total); the controller's plane-0 actions and SkipExpert are filtered out. Budget curves therefore start at P0 + non-expert weights + KV.
- `enforce_eager` is required for ABR serving (controller runs in Python between steps); baselines use vLLM defaults, which favours them on speed.
- The first ABR hub run will activate all experts during vLLM's memory-profile pass.

## Next actions, in order

Mixed-KV on Marco-Nano is the active path (`docs/handoff.md`). ABR stays blocked until `eval.kvmix_report` has been run on the GPU.

1. `setup.sh`, then `gate_kv.sh` (stops if vLLM rejects the Marco-Nano architecture).
2. `run_native.sh`, `run_sensitivity.sh`, `run_kvmix.sh`.
3. `eval.kvmix_report`. Write the GPU numbers into this file only after a gate prints PASS.
4. Only then point ABR at Marco-Nano. The Qwen3-30B-A3B soak check (`48 * 128`) does not apply to this model.
