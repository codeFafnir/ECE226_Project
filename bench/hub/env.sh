#!/usr/bin/env bash
# Source in every hub terminal. Keeps every cache and big file off the nearly full home disk.
export BIG="/tmp/$USER"
mkdir -p "$BIG"/{uv_cache,hf,venvs,results,bank,derived,tmp,cache}
export UV_CACHE_DIR="$BIG/uv_cache"
# cache and venv are both under /tmp, so hardlinks halve disk writes and page-cache pressure
export UV_LINK_MODE=hardlink
export UV_HTTP_TIMEOUT=600
export UV_CONCURRENT_DOWNLOADS=2
export UV_CONCURRENT_INSTALLS=1
export HF_HOME="$BIG/hf"
# The xet downloader buffers heavily in RAM; plain HTTP downloads stream to disk.
export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
export TMPDIR="$BIG/tmp"
# vLLM, Triton, torch compile caches and ~/.cache default to home and fill it.
export XDG_CACHE_HOME="$BIG/cache"
export VLLM_CACHE_ROOT="$BIG/cache/vllm"
export TRITON_CACHE_DIR="$BIG/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$BIG/cache/inductor"
export RESULTS="$BIG/results" BANK_DIR="$BIG/bank" DERIVED_DIR="$BIG/derived"
# One visible core: stop BLAS/OpenMP oversubscription.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
# Less host RAM: cap glibc arenas, skip .pyc writes, no pip cache.
export MALLOC_ARENA_MAX=2 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
# Less terminal output (floods kill web terminals and notebook kernels) and no telemetry threads.
export UV_NO_PROGRESS=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TQDM_DISABLE=1 VLLM_LOGGING_LEVEL=WARNING
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1
# Less GPU fragmentation under tight budgets.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Python tracebacks on native crashes and unbuffered logs.
export PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1
