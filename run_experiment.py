"""Run training-free OSCAR + OptR FP8 KV-cache experiments on Qwen3.5-4B."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, DynamicCache, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration

from eval_benchmarks import (
    build_ruler_dataset,
    extract_mc_answer,
    load_gpqa_splits,
    score_ruler_item,
)
from oscar_optr_kv import (
    FP8DynamicCache,
    LayerRotationParams,
    _get_text_layers,
    bf16_kv_cache_bytes,
    calibrate_oscar_optr,
    dequantize_fp8_grouped,
    patch_qwen3_5_rotations,
    quantize_fp8_grouped,
    unpatch_qwen3_5_rotations,
)

CACHE_DIR = Path(".cache")
MODEL_ID = "Qwen/Qwen3.5-4B"


def load_qwen3_5_text_model(device: str = "cuda") -> tuple[Any, Any]:
    """Load Qwen/Qwen3.5-4B in bfloat16, stripping vision tower if loaded via ConditionalGeneration."""
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    try:
        model = Qwen3_5ForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map=device)
    except Exception:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cpu")
        if hasattr(model, "model") and hasattr(model.model, "visual"):
            del model.model.visual
        gc.collect()
        model = model.to(device)
    model.eval()
    return model, tok


def format_chat(tok: Any, prompt: str, enable_thinking: bool) -> torch.Tensor:
    messages = [{"role": "user", "content": prompt}]
    try:
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok(text, return_tensors="pt")["input_ids"]


@torch.no_grad()
def collect_or_load_gpqa_main_traces(
    model: Any,
    tok: Any,
    target_tokens: int = 7200,
    min_trace_tokens: int = 328,
    max_new_tokens: int = 512,
    trace_path: Path = CACHE_DIR / "gpqa_main_traces.pt",
) -> list[dict[str, torch.Tensor]]:
    """Collect BF16 GPQA-Main reasoning traces (following OptR arXiv:2608.02691) or load cached."""
    if trace_path.exists():
        data = torch.load(trace_path, map_location="cpu", weights_only=False)
        print(f"[Calib] Loaded cached GPQA-Main traces: {len(data['traces'])} seqs, {data['total_tokens']} tokens")
        return data["traces"]

    cal_items, _ = load_gpqa_splits(seed=42)
    traces: list[dict[str, torch.Tensor]] = []
    total_tokens = 0
    device = next(model.parameters()).device

    t0 = time.time()
    for item in cal_items:
        if total_tokens >= target_tokens:
            break
        prompt_ids = format_chat(tok, item.prompt, enable_thinking=True).to(device)
        attn_mask = torch.ones_like(prompt_ids)
        cache = DynamicCache(config=model.config)
        out_ids = model.generate(
            input_ids=prompt_ids,
            attention_mask=attn_mask,
            past_key_values=cache,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
        )
        seq_len = int(out_ids.shape[1])
        if seq_len >= min_trace_tokens:
            traces.append({"input_ids": out_ids.cpu()})
            total_tokens += seq_len
            print(f"[Calib] Collected trace {len(traces)} (len={seq_len}, total={total_tokens}/{target_tokens})")
        del cache, out_ids, prompt_ids
        torch.cuda.empty_cache()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"traces": traces, "total_tokens": total_tokens, "elapsed_s": time.time() - t0}, trace_path)
    print(f"[Calib] Saved {len(traces)} traces ({total_tokens} tokens) in {time.time() - t0:.1f}s")
    return traces


@torch.no_grad()
def run_sanity_checks(
    model: Any,
    tok: Any,
    rotations: dict[int, LayerRotationParams],
    traces: list[dict[str, torch.Tensor]],
    group_size: int,
) -> dict[str, Any]:
    """Verify BF16 rotation invariance and measure FP8 KV reconstruction MSE before vs after rotation."""
    device = next(model.parameters()).device
    sample_ids = traces[0]["input_ids"][:, :512].to(device)

    # 1. BF16 invariance check: unpatched vs patched (both using BF16 KV)
    out_orig = model(input_ids=sample_ids, use_cache=False).logits[:, -1, :].float()
    orig_fwds = patch_qwen3_5_rotations(model, rotations)
    try:
        out_rot = model(input_ids=sample_ids, use_cache=False).logits[:, -1, :].float()
    finally:
        unpatch_qwen3_5_rotations(model, orig_fwds)

    max_logit_diff = float((out_orig - out_rot).abs().max().item())
    kl_div = float(F.kl_div(F.log_softmax(out_rot, dim=-1), F.softmax(out_orig, dim=-1), reduction="batchmean").item())

    # 2. Measure layerwise K/V FP8 quantization MSE on last calibration trace (naive vs OSCAR+OptR)
    probe_ids = traces[-1]["input_ids"][:, :512].to(device)
    naive_cache = DynamicCache(config=model.config)
    model(input_ids=probe_ids, past_key_values=naive_cache, use_cache=True)

    rot_cache = DynamicCache(config=model.config)
    orig_fwds = patch_qwen3_5_rotations(model, rotations)
    try:
        model(input_ids=probe_ids, past_key_values=rot_cache, use_cache=True)
    finally:
        unpatch_qwen3_5_rotations(model, orig_fwds)

    k_mse_naive, k_mse_rot = [], []
    v_mse_naive, v_mse_rot = [], []
    layers = _get_text_layers(model)
    for layer in layers:
        if getattr(layer, "layer_type", None) != "full_attention":
            continue
        lidx = layer.self_attn.layer_idx
        k_orig = naive_cache.layers[lidx].keys
        v_orig = naive_cache.layers[lidx].values
        kq_n, ks_n = quantize_fp8_grouped(k_orig, group_size=group_size)
        vq_n, vs_n = quantize_fp8_grouped(v_orig, group_size=group_size)
        k_mse_naive.append(float((k_orig - dequantize_fp8_grouped(kq_n, ks_n, k_orig.dtype)).float().pow(2).mean().item()))
        v_mse_naive.append(float((v_orig - dequantize_fp8_grouped(vq_n, vs_n, v_orig.dtype)).float().pow(2).mean().item()))

        k_r = rot_cache.layers[lidx].keys
        v_r = rot_cache.layers[lidx].values
        kq_r, ks_r = quantize_fp8_grouped(k_r, group_size=group_size)
        vq_r, vs_r = quantize_fp8_grouped(v_r, group_size=group_size)
        k_mse_rot.append(float((k_r - dequantize_fp8_grouped(kq_r, ks_r, k_r.dtype)).float().pow(2).mean().item()))
        v_mse_rot.append(float((v_r - dequantize_fp8_grouped(vq_r, vs_r, v_r.dtype)).float().pow(2).mean().item()))

    res = {
        "bf16_invariance_max_logit_diff": max_logit_diff,
        "bf16_invariance_kl": kl_div,
        "group_size": group_size,
        "mean_k_fp8_mse_naive": sum(k_mse_naive) / len(k_mse_naive),
        "mean_k_fp8_mse_oscar_optr": sum(k_mse_rot) / len(k_mse_rot),
        "mean_v_fp8_mse_naive": sum(v_mse_naive) / len(v_mse_naive),
        "mean_v_fp8_mse_oscar_optr": sum(v_mse_rot) / len(v_mse_rot),
    }
    print("[Sanity]", json.dumps(res, indent=2))
    del naive_cache, rot_cache
    torch.cuda.empty_cache()
    return res


@torch.no_grad()
def generate_one(
    model: Any,
    tok: Any,
    prompt: str,
    mode: str,
    rotations: dict[int, LayerRotationParams] | None,
    group_size: int,
    max_new_tokens: int,
    enable_thinking: bool,
) -> tuple[str, int, int, int, float]:
    """Run one generation under mode in {'bf16_kv', 'naive_fp8_kv', 'oscar_optr_fp8_kv'}."""
    device = next(model.parameters()).device
    input_ids = format_chat(tok, prompt, enable_thinking=enable_thinking).to(device)
    prompt_len = int(input_ids.shape[1])

    orig_fwds = None
    if mode == "bf16_kv":
        cache = DynamicCache(config=model.config)
    elif mode == "naive_fp8_kv":
        cache = FP8DynamicCache(config=model.config, group_size=group_size)
    elif mode == "oscar_optr_fp8_kv":
        assert rotations is not None
        orig_fwds = patch_qwen3_5_rotations(model, rotations)
        cache = FP8DynamicCache(config=model.config, group_size=group_size)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    try:
        # Prefill explicitly with input_ids[:, :-1] if >1 token? No, standard generate works cleanly with cache.
        out_ids = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            past_key_values=cache,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
        )
        elapsed = time.time() - t0
        gen_ids = out_ids[0, prompt_len:]
        gen_len = int(gen_ids.numel())
        text = tok.decode(gen_ids, skip_special_tokens=True)
        kv_bytes = cache.kv_cache_bytes() if isinstance(cache, FP8DynamicCache) else bf16_kv_cache_bytes(cache)
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    finally:
        if orig_fwds is not None:
            unpatch_qwen3_5_rotations(model, orig_fwds)
        del cache, input_ids
        torch.cuda.empty_cache()

    return text, prompt_len, gen_len, kv_bytes, peak_vram_mb


def eval_ruler(
    model: Any,
    tok: Any,
    rotations: dict[int, LayerRotationParams],
    group_size: int,
    lengths: tuple[int, ...],
    samples_per_task: int,
) -> dict[str, Any]:
    items = build_ruler_dataset(tok, lengths=lengths, samples_per_task=samples_per_task, seed=42)
    print(f"[RULER] Built {len(items)} items across lengths={lengths}")
    results: dict[str, Any] = {}
    modes = ["bf16_kv", "naive_fp8_kv", "oscar_optr_fp8_kv"]

    for mode in modes:
        by_len: dict[int, list[float]] = {l: [] for l in lengths}
        by_task_len: dict[str, list[float]] = {}
        kv_mb_by_len: dict[int, list[float]] = {l: [] for l in lengths}
        peak_vram = 0.0
        t0 = time.time()

        for idx, item in enumerate(items):
            resp, p_len, g_len, kv_b, vram_mb = generate_one(
                model,
                tok,
                item.prompt,
                mode=mode,
                rotations=rotations,
                group_size=group_size,
                max_new_tokens=48,
                enable_thinking=False,
            )
            sc = score_ruler_item(item, resp)
            by_len[item.target_len].append(sc)
            key = f"{item.target_len}_{item.task}"
            by_task_len.setdefault(key, []).append(sc)
            kv_mb_by_len[item.target_len].append(kv_b / (1024**2))
            peak_vram = max(peak_vram, vram_mb)
            if (idx + 1) % 15 == 0 or (idx + 1) == len(items):
                print(f"[RULER][{mode}] {idx + 1}/{len(items)} done | last={item.task}@{item.target_len} score={sc:.2f} kv={kv_b/(1024**2):.1f}MB")

        results[mode] = {
            "overall_acc": sum(s for v in by_len.values() for s in v) / len(items),
            "by_length": {str(l): sum(v) / len(v) for l, v in by_len.items()},
            "by_task_length": {k: sum(v) / len(v) for k, v in sorted(by_task_len.items())},
            "avg_kv_mb_by_length": {str(l): sum(v) / len(v) for l, v in kv_mb_by_len.items()},
            "peak_vram_mb": peak_vram,
            "elapsed_s": time.time() - t0,
        }
        print(f"[RULER][{mode}] Summary:", json.dumps(results[mode], indent=2))
    return results


def eval_gpqa_diamond(
    model: Any,
    tok: Any,
    rotations: dict[int, LayerRotationParams],
    group_size: int,
    limit: int | None = None,
    max_new_tokens: int = 1024,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    _, eval_items = load_gpqa_splits(seed=42)
    if limit is not None:
        eval_items = eval_items[:limit]
    print(f"[GPQA-Diamond] Evaluating {len(eval_items)} items (max_new_tokens={max_new_tokens}, thinking={enable_thinking})")
    results: dict[str, Any] = {}
    modes = ["bf16_kv", "naive_fp8_kv", "oscar_optr_fp8_kv"]

    for mode in modes:
        correct = 0
        parsed = 0
        gen_tokens = 0
        kv_mbs = []
        peak_vram = 0.0
        t0 = time.time()

        for idx, item in enumerate(eval_items):
            resp, p_len, g_len, kv_b, vram_mb = generate_one(
                model,
                tok,
                item.prompt,
                mode=mode,
                rotations=rotations,
                group_size=group_size,
                max_new_tokens=max_new_tokens,
                enable_thinking=enable_thinking,
            )
            pred = extract_mc_answer(resp)
            if pred is not None:
                parsed += 1
            if pred == item.gold_letter:
                correct += 1
            gen_tokens += g_len
            kv_mbs.append(kv_b / (1024**2))
            peak_vram = max(peak_vram, vram_mb)
            if (idx + 1) % 10 == 0 or (idx + 1) == len(eval_items):
                print(
                    f"[GPQA][{mode}] {idx + 1}/{len(eval_items)} | acc={correct/(idx+1):.3f} "
                    f"({correct}/{idx+1}) parsed={parsed}/{idx+1} avg_gen={gen_tokens/(idx+1):.0f}"
                )

        results[mode] = {
            "num_items": len(eval_items),
            "accuracy": correct / len(eval_items),
            "correct": correct,
            "parsed": parsed,
            "avg_gen_tokens": gen_tokens / len(eval_items),
            "avg_kv_mb": sum(kv_mbs) / len(kv_mbs),
            "peak_vram_mb": peak_vram,
            "elapsed_s": time.time() - t0,
        }
        print(f"[GPQA][{mode}] Summary:", json.dumps(results[mode], indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["calibrate", "sanity", "ruler", "gpqa", "all"], default="all")
    parser.add_argument("--group-size", type=int, default=256, help="FP8 KV group size (256=per-token-head, 64=per-group-64)")
    parser.add_argument("--rope-split", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--ruler-lengths", type=int, nargs="+", default=[4096, 8192, 16384])
    parser.add_argument("--ruler-samples", type=int, default=10)
    parser.add_argument("--gpqa-limit", type=int, default=None)
    parser.add_argument("--gpqa-max-new", type=int, default=1024)
    parser.add_argument("--gpqa-thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--calib-tokens", type=int, default=7200)
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rot_path = CACHE_DIR / f"oscar_optr_rotations_split{int(args.rope_split)}.pt"
    results_path = CACHE_DIR / "results.json"

    model, tok = load_qwen3_5_text_model("cuda")
    traces = collect_or_load_gpqa_main_traces(model, tok, target_tokens=args.calib_tokens)

    if rot_path.exists() and args.phase != "calibrate":
        saved = torch.load(rot_path, map_location="cuda", weights_only=False)
        rotations = saved["rotations"]
        calib_meta = saved["meta"]
        print(f"[Calib] Loaded rotations from {rot_path}")
    else:
        t0 = time.time()
        rotations, calib_meta = calibrate_oscar_optr(
            model,
            traces,
            rope_dim=64,
            rope_block_split=args.rope_split,
            use_gsr=True,
            use_bit_reversal=True,
            dtype=torch.bfloat16,
        )
        calib_meta["calib_time_s"] = time.time() - t0
        torch.save({"rotations": {k: LayerRotationParams(v.layer_idx, v.mu_k.cpu(), v.r_k.cpu(), v.r_v.cpu()) for k, v in rotations.items()}, "meta": calib_meta}, rot_path)
        print("[Calib] Meta:", json.dumps(calib_meta, indent=2))

    existing = json.loads(results_path.read_text()) if results_path.exists() else {}
    existing["calib_meta"] = calib_meta
    existing["group_size"] = args.group_size

    if args.phase in ("sanity", "all"):
        existing["sanity"] = run_sanity_checks(model, tok, rotations, traces, group_size=args.group_size)
        results_path.write_text(json.dumps(existing, indent=2))

    if args.phase in ("ruler", "all"):
        existing["ruler"] = eval_ruler(
            model,
            tok,
            rotations,
            group_size=args.group_size,
            lengths=tuple(args.ruler_lengths),
            samples_per_task=args.ruler_samples,
        )
        results_path.write_text(json.dumps(existing, indent=2))

    if args.phase in ("gpqa", "all"):
        existing["gpqa_diamond"] = eval_gpqa_diamond(
            model,
            tok,
            rotations,
            group_size=args.group_size,
            limit=args.gpqa_limit,
            max_new_tokens=args.gpqa_max_new,
            enable_thinking=args.gpqa_thinking,
        )
        results_path.write_text(json.dumps(existing, indent=2))


if __name__ == "__main__":
    main()
