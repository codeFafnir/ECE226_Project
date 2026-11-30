#!/usr/bin/env bash
# P0 probe for the JupyterHub A6000 terminal. Read-only; prints facts needed by later phases.
set -uo pipefail
echo "== gpu =="; nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,compute_cap --format=csv
echo "== other gpu procs =="; nvidia-smi --query-compute-apps=pid,used_memory --format=csv
echo "== cpu/ram =="; nproc; free -g | sed -n 1,2p
echo "== disk (home, scratch candidates) =="; df -h "$HOME" /tmp /scratch /data /mnt 2>/dev/null | sort -u
echo "== quota =="; quota -s 2>/dev/null || echo "no quota cmd"
echo "== python =="; python3 --version; command -v uv || echo "uv not installed"
echo "== HF reachability =="; curl -sS -o /dev/null -w "huggingface.co %{http_code}\n" --max-time 10 https://huggingface.co || echo "HF unreachable"
echo "== pod memory limit (OOM kill threshold; free -g shows host RAM, not this) =="
cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null; cat /sys/fs/cgroup/memory.current 2>/dev/null
echo "== ulimit locked memory (pinned host banks) =="; ulimit -l
