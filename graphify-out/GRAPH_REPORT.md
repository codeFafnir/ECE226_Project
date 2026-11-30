# Graph Report - /Users/raghu/coding/ECE226/ECE226_Project  (2026-11-29)

## Corpus Check
- Corpus is ~12,141 words - fits in a single context window. You may not need a graph.

## Summary
- 680 nodes · 1765 edges · 42 communities (38 shown, 4 thin omitted)
- Extraction: 70% EXTRACTED · 29% INFERRED · 1% AMBIGUOUS · INFERRED: 509 edges (avg confidence: 0.55)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Policy Type Graph|Policy Type Graph]]
- [[_COMMUNITY_Qwen3 MoE Forward|Qwen3 MoE Forward]]
- [[_COMMUNITY_Plane Store and Pools|Plane Store and Pools]]
- [[_COMMUNITY_Quant and Nested MoE|Quant and Nested MoE]]
- [[_COMMUNITY_SPEED-Bench Loaders|SPEED-Bench Loaders]]
- [[_COMMUNITY_Server and Model Config|Server and Model Config]]
- [[_COMMUNITY_Mixed KV Attention|Mixed KV Attention]]
- [[_COMMUNITY_ABR Controller Decisions|ABR Controller Decisions]]
- [[_COMMUNITY_Eval Metrics and Loadgen|Eval Metrics and Loadgen]]
- [[_COMMUNITY_Decoder Attention Layers|Decoder Attention Layers]]
- [[_COMMUNITY_Residual Plane Quant|Residual Plane Quant]]
- [[_COMMUNITY_KV Compression Papers|KV Compression Papers]]
- [[_COMMUNITY_Expert Compute Paths|Expert Compute Paths]]
- [[_COMMUNITY_FreeToken Streaming Pattern|FreeToken Streaming Pattern]]
- [[_COMMUNITY_SPEED-Bench Eval Contract|SPEED-Bench Eval Contract]]
- [[_COMMUNITY_Reference Serving Baselines|Reference Serving Baselines]]
- [[_COMMUNITY_BOLA Policy and Probes|BOLA Policy and Probes]]
- [[_COMMUNITY_KV Tier Controller|KV Tier Controller]]
- [[_COMMUNITY_Triton CUDA Stub|Triton CUDA Stub]]
- [[_COMMUNITY_Quant Algorithm Citations|Quant Algorithm Citations]]
- [[_COMMUNITY_KV Backend Protocol|KV Backend Protocol]]
- [[_COMMUNITY_Routing Predictor|Routing Predictor]]
- [[_COMMUNITY_Experiment Matrix Config|Experiment Matrix Config]]
- [[_COMMUNITY_Results Aggregator|Results Aggregator]]
- [[_COMMUNITY_KL Bar Plots|KL Bar Plots]]
- [[_COMMUNITY_Baseline Policy Aliases|Baseline Policy Aliases]]
- [[_COMMUNITY_Ada Platform Probe|Ada Platform Probe]]
- [[_COMMUNITY_Bit Unpack Constraint|Bit Unpack Constraint]]
- [[_COMMUNITY_Reference Launch Script|Reference Launch Script]]
- [[_COMMUNITY_Offline Bench Script|Offline Bench Script]]

## God Nodes (most connected - your core abstractions)
1. `ModelConfig` - 53 edges
2. `KVBackend` - 38 edges
3. `ExpertBackend` - 34 edges
4. `Qwen3MoeLM` - 31 edges
5. `Observation` - 31 edges
6. `ControllerParams` - 31 edges
7. `FetchPlane` - 31 edges
8. `KvTier` - 30 edges
9. `MixedKVManager` - 29 edges
10. `ExpertState` - 29 edges

## Surprising Connections (you probably didn't know these)
- `Sim Sweep abr lru hobbit` --semantically_similar_to--> `ensure_experts LRU`  [INFERRED] [semantically similar]
  bench/run_all.sh → docs/allowed_apis.md
- `Thinking Disabled` --semantically_similar_to--> `HF Qwen3-MoE Contract`  [INFERRED] [semantically similar]
  eval/configs/default.json → docs/allowed_apis.md
- `Ada Platform Probe` --semantically_similar_to--> `measure_pcie_bw`  [INFERRED] [semantically similar]
  bench/probe_ada.py → docs/allowed_apis.md
- `lm-eval Local Completions` --conceptually_related_to--> `run_eval`  [AMBIGUOUS]
  docs/allowed_apis.md → eval/run.py
- `MixedKVManager` --semantically_similar_to--> `test_pinned_kv_not_demoted_candidate_only_unpinned()`  [INFERRED] [semantically similar]
  abrmoe/kv/manager.py → tests/test_policy.py

## Hyperedges (group relationships)
- **FreeToken MoE Streaming Pattern** — allowed_apis_offload_moe_cache, allowed_apis_host_bank, allowed_apis_row_store, allowed_apis_prefetch_split, allowed_apis_ensure_experts [EXTRACTED 1.00]
- **Reference Baseline Trio** — launch_references_r1_vllm_fp8, launch_references_r2_vllm_bf16_offload, launch_references_r3_llamacpp [EXTRACTED 1.00]
- **Offline Bench Pipeline** — run_all_offline_subset, run_run_eval, aggregate_aggregate, run_all_sim_sweep [EXTRACTED 1.00]
- **Joint Expert and KV ABR Selection** — controller_decide, controller_candidate_fetch, controller_candidate_demote, controller_candidate_kv, bandwidth_stall_seconds, types_observation [EXTRACTED 1.00]
- **Nested Residual 2-bit Plane Construction** — planes_build_residual_planes, hadamard_apply_incoherence_weight, gptq_quantize_weight_2bit, gptq_hqq_weight_2bit, gptq_dequant_2bit, planes_planebundle [EXTRACTED 1.00]
- **Routed Expert Compute Paths** — protocols_expertbackend, layers_naiveexpertbackend, nested_moe_nested_moe_reference, triton_moe_launch_nested_moe_cuda [INFERRED 0.75]
- **Expert plane fetch into a GPU slot** — stream_executor_streamexecutor_fetch, store_plane_pools_planeslotpool_ensure, store_host_banks_diskplanestore_read_rows_into, store_plane_pools_planeslotpool_copy_rows, store_plane_pools_multiplanepools_set_rung [EXTRACTED 1.00]
- **Mixed-precision KV page residency and attention** — kv_manager_mixedkvmanager, kv_manager_pagemeta, kv_manager_fake_quant_kv, kv_manager_mixedkvmanager_attention, kv_manager_mixedkvmanager_retier [EXTRACTED 1.00]
- **FreeToken-style prefill hit staging** — store_prefill_prefilldoublebuffer, store_prefill_hit_miss_split, store_prefill_gather_hits_to_stage, store_plane_pools_planeslotpool [INFERRED 0.82]

## Communities (42 total, 4 thin omitted)

### Community 0 - "Policy Type Graph"
Cohesion: 0.09
Nodes (93): float, int, Action, ControllerParams, ExpertState, Observation, Action, ControllerParams (+85 more)

### Community 1 - "Qwen3 MoE Forward"
Cohesion: 0.10
Nodes (47): device, dtype, ExpertBackend, float, int, KVBackend, ModelConfig, Tensor (+39 more)

### Community 2 - "Plane Store and Pools"
Cohesion: 0.05
Nodes (45): int, Path, Tensor, bool, int, Path, Tensor, device (+37 more)

### Community 3 - "Quant and Nested MoE"
Cohesion: 0.07
Nodes (51): int, Tensor, int, Tensor, bool, device, dtype, int (+43 more)

### Community 4 - "SPEED-Bench Loaders"
Cohesion: 0.09
Nodes (39): AsyncClient, Prompt, Pydantic Prompt records for evaluation loaders., load_speedbench(), nvidia/SPEED-Bench loaders (qualitative + throughput splits)., Offline-friendly stub for CI without HF download., synthetic_speedbench(), turns_to_text() (+31 more)

### Community 5 - "Server and Model Config"
Cohesion: 0.10
Nodes (35): float, int, str, Tensor, qwen3_30b_a3b_config(), Qwen3-MoE config used by the standalone forward (mirrors HF Qwen3MoeConfig field, Verified HF config for Qwen/Qwen3-30B-A3B (config.json)., Small random config for CPU parity tests (2 layers, 8 experts). (+27 more)

### Community 6 - "Mixed KV Attention"
Cohesion: 0.09
Nodes (25): ABR-MoE: Adaptive-Bitrate Expert Streaming + Attention-Aware Mixed KV Compressio, float, int, Tensor, float, int, KvTier, Tensor (+17 more)

### Community 7 - "ABR Controller Decisions"
Cohesion: 0.15
Nodes (23): Bandwidth Sample, Harmonic Mean Bandwidth, Transfer Stall Seconds, HOBBIT-like Baseline, LRU Fixed 4-bit Baseline, Static Mixed-Rung Baseline, EdgeMoE, FreeToken (+15 more)

### Community 8 - "Eval Metrics and Loadgen"
Cohesion: 0.14
Nodes (22): aggregate, Aggregate Row, lm-eval Local Completions, LatencySample, PerfReport, Non-Streaming TTFT Equals E2E, Closed-Loop Load Generator, KlReport (+14 more)

### Community 9 - "Decoder Attention Layers"
Cohesion: 0.18
Nodes (18): Paged Decode Attention, HF Qwen3MoeConfig Contract, Model Config, Qwen3-30B-A3B Config, Tiny CPU Parity Config, Apply Rotary Position Embedding, Grouped-Query Attention, Causal Attention Mask (+10 more)

### Community 10 - "Residual Plane Quant"
Cohesion: 0.16
Nodes (17): Bank Write Spec, Write Aligned Plane Bank, Frantar et al. GPTQ, HQQ 2-bit Fallback, Pack 2-bit Weights, GPTQ 2-bit Quantize, Incoherence Weight Transform, Block Hadamard (+9 more)

### Community 11 - "KV Compression Papers"
Cohesion: 0.13
Nodes (17): vLLM WNA16 Fused MoE, H2O, KIVI, KV Compression Algorithms, Dequant Planes Then SwiGLU, SnapKV, StreamingLLM, ABR-MoE (+9 more)

### Community 12 - "Expert Compute Paths"
Cohesion: 0.17
Nodes (16): Dequant 2-bit Weights, Unpack 2-bit Weights, Dense BF16 Expert Bank, Naive Expert Backend, Sparse MoE Block, Top-K Router, Seeded Weight Init, Nested Plane Expert MLP (+8 more)

### Community 13 - "FreeToken Streaming Pattern"
Cohesion: 0.22
Nodes (14): ensure_experts LRU, fetch_fraction PCIe/CPU Split, FreeToken MoE Streaming, HostBank Pinned Staging, measure_pcie_bw, OffloadMoeCache, Expert Pool Geometry, Hit/Miss Prefetch Split (+6 more)

### Community 14 - "SPEED-Bench Eval Contract"
Cohesion: 0.19
Nodes (13): Qwen3MoeExperts, HF Qwen3-MoE Contract, Qwen3MoeTopKRouter, nvidia/SPEED-Bench, Default Dataset Suite, Thinking Disabled, Default Experiment Matrix, GPU Memory Budgets (+5 more)

### Community 15 - "Reference Serving Baselines"
Cohesion: 0.23
Nodes (13): Verified Qwen3-30B-A3B Shapes, vLLM and llama.cpp References, Comparison Systems, R1 vLLM FP8, R2 vLLM BF16 CPU Offload, R3 llama.cpp CPU MoE, R1 Is Speed and Quality Upper Bound, R2 Is BF16 Quality Reference (+5 more)

### Community 16 - "BOLA Policy and Probes"
Cohesion: 0.25
Nodes (11): ABR Harmonic-Mean Bandwidth, Ada Platform Probe Contract, BOLA Drift-Plus-Penalty, Neely Drift-Plus-Penalty, BOLA Quality-Bytes-Stall Objective, Phase 0 Verified APIs, RTX 6000 Ada, Phase 0 Documentation Discovery (+3 more)

### Community 17 - "KV Tier Controller"
Cohesion: 0.28
Nodes (9): SnapKV Window Importance, KV Retier Candidates, KV Distortion, Virtual Queue Update, Controller Parameters, Evict KV Action, KV Page State, KV Quantization Tier (+1 more)

### Community 18 - "Triton CUDA Stub"
Cohesion: 0.25
Nodes (8): bool, str, launch_nested_moe_cuda(), Optional Triton nested-plane MoE kernels (CUDA). Falls back to raising if Triton, Documented unpack pattern (no invented intrinsic)., Placeholder entry — implemented when CUDA/triton present on Ada pod., triton_available(), unpack_2bit_triton_expr_doc()

### Community 19 - "Quant Algorithm Citations"
Cohesion: 0.25
Nodes (9): Frantar et al. GPTQ, GPTQ, HQQ, QuaRot/QuIP# Hadamard, HQQ for Calibration-Starved Experts, SDPA Does Not Return Probs, Score-Emitting Attention Kernel, Phase 3 Traces (+1 more)

### Community 20 - "KV Backend Protocol"
Cohesion: 0.28
Nodes (5): float, int, Tensor, Append K/V for this layer; return full K/V used by attention., Return (attn_output [B,H,T,D], optional page attention mass).

### Community 21 - "Routing Predictor"
Cohesion: 0.36
Nodes (7): float, blend_lookahead(), ewma_update(), Lookahead + EWMA routing predictor. Pure functions., pi_hat = blend * lookahead + (1-blend) * ewma; renormalize., softmax_logits(), test_ewma_blend()

### Community 22 - "Experiment Matrix Config"
Cohesion: 0.29
Nodes (6): budgets_gb, concurrency, datasets, enable_thinking, repeats, systems

### Community 23 - "Results Aggregator"
Cohesion: 0.53
Nodes (5): aggregate(), main(), Path, Aggregate bench/results/*/summary.json into a table JSON., Row

### Community 24 - "KL Bar Plots"
Cohesion: 0.60
Nodes (4): main(), plot_kl_bars(), Path, Plot Pareto / bars from aggregate.json (matplotlib).

### Community 25 - "Baseline Policy Aliases"
Cohesion: 0.50
Nodes (4): LFU Baseline, Lookahead-EWMA Blend, EWMA Probability Update, Softmax Logits

## Ambiguous Edges - Review These
- `test_executor_fetch_demote()` → `.demote()`  [AMBIGUOUS]
  tests/test_sim_integration.py · relation: references
- `KV Compression Algorithms` → `Phase 7 Mixed KV`  [AMBIGUOUS]
  docs/retrospective.md · relation: conceptually_related_to
- `lm-eval Local Completions` → `run_eval`  [AMBIGUOUS]
  docs/allowed_apis.md · relation: conceptually_related_to
- `GPU Memory Budgets` → `R2 vLLM BF16 CPU Offload`  [AMBIGUOUS]
  eval/configs/default.json · relation: conceptually_related_to
- `load_speedbench` → `EvalConfig`  [AMBIGUOUS]
  eval/run.py · relation: conceptually_related_to
- `Runtime VRAM Budget` → `Controller Observation`  [AMBIGUOUS]
  abrmoe/model/config.py · relation: shares_data_with
- `Expert Backend Protocol` → `Triton Nested MoE Launch`  [AMBIGUOUS]
  abrmoe/kernels/triton_moe.py · relation: implements
- `Top-K Router` → `Controller Observation`  [AMBIGUOUS]
  abrmoe/policy/types.py · relation: conceptually_related_to
- `Contiguous BF16 KV Cache` → `KV Page State`  [AMBIGUOUS]
  abrmoe/model/layers.py · relation: conceptually_related_to
- `Expert Residency State` → `Fetch Plane Action`  [AMBIGUOUS]
  abrmoe/policy/controller.py · relation: conceptually_related_to
- `Controller Parameters` → `SnapKV Window Importance`  [AMBIGUOUS]
  abrmoe/policy/types.py · relation: conceptually_related_to
- `Refine Plane Action` → `Lyapunov ABR Decide`  [AMBIGUOUS]
  abrmoe/policy/types.py · relation: conceptually_related_to
- `Promote Host Action` → `Lyapunov ABR Decide`  [AMBIGUOUS]
  abrmoe/policy/types.py · relation: conceptually_related_to
- `Action Batch` → `Lyapunov ABR Decide`  [AMBIGUOUS]
  abrmoe/policy/types.py · relation: conceptually_related_to
- `EWMA Probability Update` → `LFU Baseline`  [AMBIGUOUS]
  abrmoe/policy/baselines.py · relation: conceptually_related_to
- `Lookahead-EWMA Blend` → `Softmax Logits`  [AMBIGUOUS]
  abrmoe/policy/predictor.py · relation: conceptually_related_to

## Knowledge Gaps
- **67 isolated node(s):** `run_all.sh script`, `launch_references.sh script`, `Tensor`, `systems`, `datasets` (+62 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What is the exact relationship between `test_executor_fetch_demote()` and `.demote()`?**
  _Edge tagged AMBIGUOUS (relation: references) - confidence is low._
- **What is the exact relationship between `KV Compression Algorithms` and `Phase 7 Mixed KV`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `lm-eval Local Completions` and `run_eval`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `GPU Memory Budgets` and `R2 vLLM BF16 CPU Offload`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `load_speedbench` and `EvalConfig`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `Runtime VRAM Budget` and `Controller Observation`?**
  _Edge tagged AMBIGUOUS (relation: shares_data_with) - confidence is low._
- **What is the exact relationship between `Expert Backend Protocol` and `Triton Nested MoE Launch`?**
  _Edge tagged AMBIGUOUS (relation: implements) - confidence is low._