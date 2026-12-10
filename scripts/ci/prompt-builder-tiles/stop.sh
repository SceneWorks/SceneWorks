#!/usr/bin/env bash
# SW-7481 — the prompt-builder-tiles workflow's always() stop step.
#
# A cancel or job timeout never reaches run.mjs: the Metal lease supervisor runs it in its own
# session and defers SIGINT/SIGTERM until everything it owns has exited. The runner's orphan
# cleanup at job end SIGKILLs whatever is still running, which for the MLX worker means a kill
# mid-render. So this stops the app first, in order:
#   1. the worker: SIGTERM (its graceful stop path) to the guard's child, then up to
#      PB_TILES_STOP_WORKER_SECONDS (default 600; an idle worker has taken 171 s) for the guard to
#      exit. Never SIGKILLed here.
#   2. the API (no GPU work): SIGTERM, 30 s, then SIGKILL.
#   3. the lease supervisor: never signalled; up to PB_TILES_STOP_SUPERVISOR_SECONDS (default 120)
#      for it to exit, which it does only once the run, the tile script, the API and the worker
#      have all exited, and which releases the Metal lease.
# A normal finish has already stopped all three, and the step then only reads pids.json.
#
# A PID is acted on only while it still names this run's process, so a reused PID never touches
# another job: the guard by its command line (it names $PB_TILES_OUTPUT/logs/worker.log), the API by
# its stdout (the API takes no arguments; its stdout is $PB_TILES_OUTPUT/logs/api.log), the
# supervisor by its command line (the lease helper running prompt-builder-tiles/run.mjs).
#
# Usage: stop.sh OUTPUT_DIR
set -u

out=${1:?usage: stop.sh OUTPUT_DIR}
pids="$out/pids.json"
[ -f "$pids" ] || exit 0
given=$out
out=$(cd "$out" && pwd -P) || exit 0
worker_seconds=${PB_TILES_STOP_WORKER_SECONDS:-600}
api_seconds=${PB_TILES_STOP_API_SECONDS:-30}
supervisor_seconds=${PB_TILES_STOP_SUPERVISOR_SECONDS:-120}

# A positive integer field of pids.json, or nothing (missing, null, unreadable or not a number).
field() {
  local value
  value=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2]) or "")' "$pids" "$1" 2>/dev/null) || true
  case "$value" in '' | *[!0-9]* | 0) value='' ;; esac
  printf '%s' "$value"
}
command_of() { ps -p "$1" -o command= 2>/dev/null || true; }
is_guard() { [ -n "$1" ] && command_of "$1" | grep -qF -e "$given/logs/worker.log" -e "$out/logs/worker.log"; }
is_api() { [ -n "$1" ] && lsof -a -p "$1" -d 1 -Fn 2>/dev/null | grep -qxF -- "n$out/logs/api.log"; }
is_supervisor() {
  [ -n "$1" ] || return 1
  local command
  command=$(command_of "$1")
  case "$command" in *metal_execution_lock.py*prompt-builder-tiles/run.mjs*) return 0 ;; esac
  return 1
}
# wait_while CHECK PID SECONDS: poll once a second; succeed once CHECK no longer holds.
wait_while() {
  local i=0
  while "$1" "$2"; do
    [ "$i" -ge "$3" ] && return 1
    sleep 1
    i=$((i + 1))
  done
}

guard=$(field workerGuard)
api=$(field api)
supervisor=$(field supervisor)

if is_guard "$guard"; then
  echo "worker still running; SIGTERM and wait up to ${worker_seconds} s"
  for pid in $(pgrep -P "$guard" || true); do kill -TERM "$pid" 2>/dev/null || true; done
  if wait_while is_guard "$guard" "$worker_seconds"; then
    echo "worker exited"
  else
    echo "::warning::MLX worker still running after ${worker_seconds} s. It is not SIGKILLed here, but the runner's orphan cleanup at job end will SIGKILL it."
  fi
fi

if is_api "$api"; then
  kill -TERM "$api" 2>/dev/null || true
  if ! wait_while is_api "$api" "$api_seconds"; then
    echo "API still running after ${api_seconds} s; SIGKILL"
    kill -KILL "$api" 2>/dev/null || true
  fi
fi

if is_supervisor "$supervisor"; then
  echo "waiting up to ${supervisor_seconds} s for the Metal lease supervisor to exit"
  if ! wait_while is_supervisor "$supervisor" "$supervisor_seconds"; then
    echo "::warning::Metal lease supervisor ${supervisor} still running after ${supervisor_seconds} s: part of the run has not exited. The runner's orphan cleanup at job end will SIGKILL any survivor."
  fi
fi
exit 0
