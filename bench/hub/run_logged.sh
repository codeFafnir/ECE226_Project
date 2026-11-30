#!/usr/bin/env bash
# Runs any command fully detached with a persistent log in ~/hublogs (home survives pod restarts).
# Usage: bash bench/hub/run_logged.sh <name> <cmd...>   then: tail -f ~/hublogs/latest.log
# Files: <ts>_<name>.log (output + start/exit trailer), <ts>_<name>.log.mem (memory sample every 10 s).
set -euo pipefail
NAME="${1:?name}"; shift
export ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LOG_HOME="$HOME/hublogs"; mkdir -p "$LOG_HOME"
LOG="$LOG_HOME/$(date +%m%d_%H%M%S)_$NAME.log"
ln -sf "$LOG" "$LOG_HOME/latest.log"
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
setsid nohup bash -c '
  log="$1"; shift
  {
    echo "== start $(date) pid=$$ =="; echo "cmd: $*"
    echo "cg memory.max=$(cat /sys/fs/cgroup/memory.max 2>/dev/null) oom_kill_before=$(awk "/^oom_kill /{print \$2}" /sys/fs/cgroup/memory.events 2>/dev/null)"
    echo "ulimit -l=$(ulimit -l) venv=${VIRTUAL_ENV:-none}"
  } >>"$log"
  bash "$ROOT/bench/hub/watch.sh" "$log.mem" & wpid=$!
  rc=0; "$@" >>"$log" 2>&1 || rc=$?
  kill "$wpid" 2>/dev/null
  {
    echo "== exit rc=$rc $(date) =="
    [ "$rc" -eq 137 ] && echo "rc 137 = SIGKILL (usually the OOM killer)"
    [ "$rc" -eq 139 ] && echo "rc 139 = SIGSEGV (native crash; see faulthandler trace above)"
    echo "oom_kill_after=$(awk "/^oom_kill /{print \$2}" /sys/fs/cgroup/memory.events 2>/dev/null)"
    echo "peak cg memory (GB)=$(awk "{printf \"%.1f\",\$1/2^30}" /sys/fs/cgroup/memory.peak 2>/dev/null)"
    echo "last mem samples:"; tail -3 "$log.mem"
  } >>"$log"
' _ "$LOG" "$@" >/dev/null 2>&1 &
echo "logging to $LOG   (tail -f ~/hublogs/latest.log ; memory: $LOG.mem)"
