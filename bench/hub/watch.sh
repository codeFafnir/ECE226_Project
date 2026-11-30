#!/usr/bin/env bash
# Logs pod memory, disk and VRAM every 10 s to ~/watch.log (home survives a pod restart).
# Usage: nohup bash bench/hub/watch.sh >/dev/null 2>&1 &   ; after a crash: tail -30 ~/watch.log
cg_cur=/sys/fs/cgroup/memory.current; cg_max=/sys/fs/cgroup/memory.max
[ -r "$cg_cur" ] || { cg_cur=/sys/fs/cgroup/memory/memory.usage_in_bytes; cg_max=/sys/fs/cgroup/memory/memory.limit_in_bytes; }
while true; do
  echo "$(date +%T) cg_used_gb=$(awk '{printf "%.1f",$1/2^30}' "$cg_cur" 2>/dev/null) cg_max=$(cat "$cg_max" 2>/dev/null)" \
    "home_free=$(df -h --output=avail "$HOME" | tail -1 | tr -d ' ') tmp_free=$(df -h --output=avail /tmp | tail -1 | tr -d ' ')" \
    "vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null)" \
    "top=$(ps -eo rss,comm --sort=-rss | sed -n 2,3p | awk '{printf "%s:%dMB ",$2,$1/1024}')" >>"$HOME/watch.log"
  sleep 10
done
