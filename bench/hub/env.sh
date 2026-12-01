#!/usr/bin/env bash
# Source in every GPU terminal. Keeps caches and weights off a small home disk.
if [ -w /data ]; then
  export BIG=/data/abr
elif [ -w /mnt/nvme ]; then
  export BIG=/mnt/nvme/abr
else
  export BIG="/tmp/${USER}"
fi
mkdir -p "$BIG"/{uv_cache,hf,venvs,results,bank,derived,tmp,cache}
export UV_CACHE_DIR="$BIG/uv_cache"
export UV_LINK_MODE=copy
export UV_HTTP_TIMEOUT=600
export UV_CONCURRENT_DOWNLOADS=4
export HF_HOME="$BIG/hf"
export TMPDIR="$BIG/tmp"
export XDG_CACHE_HOME="$BIG/cache"
export VLLM_CACHE_ROOT="$BIG/cache/vllm"
export TRITON_CACHE_DIR="$BIG/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$BIG/cache/inductor"
export RESULTS="$BIG/results" BANK_DIR="$BIG/bank" DERIVED_DIR="$BIG/derived"
# g6.2xlarge has 8 vCPUs. Cap BLAS below that so it does not fight vLLM workers.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
