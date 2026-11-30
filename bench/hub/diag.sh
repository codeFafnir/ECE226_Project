#!/usr/bin/env bash
# Run right after the server comes back from a crash; paste ~/diag.txt. Usage: bash bench/hub/diag.sh
{
  echo "== now / uptime =="; date; uptime
  echo "== cgroup memory limit / usage / events (oom_kill > 0 means OOM) =="
  for f in memory.max memory.current memory.events memory.high; do echo "-- $f"; cat /sys/fs/cgroup/$f 2>/dev/null; done
  for f in memory.limit_in_bytes memory.usage_in_bytes memory.failcnt memory.oom_control; do echo "-- v1 $f"; cat /sys/fs/cgroup/memory/$f 2>/dev/null; done
  echo "== page cache vs anon in cgroup =="; grep -E "^(anon|file|file_dirty|file_writeback|shmem) " /sys/fs/cgroup/memory.stat 2>/dev/null
  echo "== is /tmp RAM-backed? =="; df -h /tmp; mount | grep -E " /tmp | / " | head -3
  echo "== survived the crash? =="; ls -d /tmp/$USER/venvs/abr /tmp/$USER/hf 2>&1; du -sh /tmp/$USER/hf 2>/dev/null
  echo "== hublogs =="; ls -t ~/hublogs 2>&1 | head; tail -40 ~/hublogs/latest.log 2>&1; tail -5 ~/hublogs/latest.log.mem 2>&1
  echo "== watch.log tail =="; tail -25 ~/watch.log 2>&1
  echo "== download log tail =="; tail -15 ~/dl_fp8.log 2>&1
  echo "== kernel log =="; dmesg 2>&1 | tail -15
  echo "== disk =="; df -h "$HOME" /tmp
} 2>&1 | tee ~/diag.txt
