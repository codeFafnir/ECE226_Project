#!/usr/bin/env bash
# Samples pod memory, disk and VRAM every 10 s. Usage: nohup bash bench/hub/watch.sh ~/watch.log >/dev/null 2>&1 &
LOG="${1:?log file}"
cg_cur=/sys/fs/cgroup/memory.current; cg_max=/sys/fs/cgroup/memory.max
[ -r "$cg_cur" ] || { cg_cur=/sys/fs/cgroup/memory/memory.usage_in_bytes; cg_max=/sys/fs/cgroup/memory/memory.limit_in_bytes; }
while true; do
  echo "$(date +%T) cg_used_gb=$(awk '{printf "%.1f",$1/2^30}' "$cg_cur" 2>/dev/null) cg_max=$(cat "$cg_max" 2>/dev/null)" \
    "oom_kill=$(awk '/^oom_kill /{print $2}' /sys/fs/cgroup/memory.events 2>/dev/null)" \
    "home_free=$(df -h --output=avail "$HOME" | tail -1 | tr -d ' ') tmp_free=$(df -h --output=avail /tmp | tail -1 | tr -d ' ')" \
    "vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null)" \
    "top=$(ps -eo rss,comm --sort=-rss | sed -n 2,4p | awk '{printf "%s:%dMB ",$2,$1/1024}')" >>"$LOG"
  sleep 10
done
