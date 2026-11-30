#!/usr/bin/env bash
# P5 on the hub: Triton dequant parity tests + microbenchmark. Fails if Triton parity breaks.
source "$(dirname "$0")/lib_abr.sh"
cd "$ROOT"
python -m pytest tests/test_p5_kernels.py -q -rs
python bench/hub/bench_kernels.py --n-experts 16 --iters 50 --out "$RESULTS/kernel_bench.json"
