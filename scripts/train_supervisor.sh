#!/bin/bash
# Long-run supervisor for roboichi.train.pretrain (run inside WSL from the repo root).
#
#   scripts/train_supervisor.sh NAME --config configs/base.toml [--set KEY=VALUE ...]
#
# - Day/night resources: DAY_START-DAY_END (default 08:00-17:30, same-day window) runs with
#   system.low_priority=true, torch_threads=4; the rest runs with low_priority=false, torch_threads=8. Each window is
#   one trainer process with max_minutes set to the time left in the window. The trainer finishes its current step,
#   evaluates and checkpoints on timeout, so a handoff overruns the boundary by a few minutes. The next window resumes
#   (system.*, compile and max_minutes are free on resume).
# - Crash restarts: a non-zero exit is followed by a resume from the latest checkpoint in the same mode. The CUDA
#   "unknown error" (docs/plans/tuning_results.md §10.6) also hits eager launches, so falling back to eager only cost
#   speed; EAGER_FALLBACK=1 restores the old behaviour (after a crash, eager until a checkpoint passes the crashed
#   step, EAGER_MIN minutes at most per launch). Runs that ask for train.compile=false stay eager throughout. Stops
#   after MAX_FAILS consecutive failed launches that made no checkpoint progress (also covers configuration errors,
#   which fail every time).
# - Run dir, latest valid checkpoint and the target step come from `pretrain --probe` with the same arguments, so they
#   match what the trainer itself resolves (runs_dir, name sanitising, damaged/partial checkpoints skipped).
# - Done when the latest valid checkpoint reaches train.max_steps.
set -u
NAME=${1:?usage: train_supervisor.sh NAME --config FILE [--set ...]}; shift
EXTRA=("$@")
[[ " ${EXTRA[*]} " == *" --config "* ]] || { echo "train_supervisor.sh: pass --config explicitly"; exit 2; }
DAY_START=${DAY_START:-0800}; DAY_END=${DAY_END:-1730}
[[ $DAY_START =~ ^[0-2][0-9][0-5][0-9]$ && $DAY_END =~ ^[0-2][0-9][0-5][0-9]$ && $DAY_START < $DAY_END ]] \
  || { echo "DAY_START/DAY_END must be HHMM with DAY_START < DAY_END"; exit 2; }
EAGER_FALLBACK=${EAGER_FALLBACK:-0}; EAGER_MIN=${EAGER_MIN:-60}; MAX_FAILS=${MAX_FAILS:-4}; NO_DAY=${NO_DAY:-0}
. .venv/bin/activate
TR=(python -u -m roboichi.train.pretrain --name "$NAME" "${EXTRA[@]}")

probe() {  # sets RUN STEP MAXS WANT_COMPILE
  local j
  j=$("${TR[@]}" --probe 2>/dev/null | tail -1) || return 1
  read -r RUN STEP MAXS WANT_COMPILE < <(python -c "import json,sys;d=json.loads(sys.argv[1]);print(d['run_dir'],d['step'],d['max_steps'],int(d['compile']))" "$j") || return 1
}
probe || { echo "probe failed: $("${TR[@]}" --probe 2>&1 | tail -3)"; exit 2; }
mkdir -p "$RUN"
LOG=$RUN.log; SUP=$RUN.supervisor.log
say() { echo "$(date '+%F %T') $*" | tee -a "$SUP"; }

window() {  # sets WIN, LEFT (minutes, fractional) and SYS for the current resource window
  local now ds de
  now=$(date +%s); ds=$(date -d "today ${DAY_START:0:2}:${DAY_START:2:2}" +%s); de=$(date -d "today ${DAY_END:0:2}:${DAY_END:2:2}" +%s)
  if ((NO_DAY)); then
    WIN=full; end=$((now + 86400)); SYS=(--set system.low_priority=false --set system.torch_threads=8)
  elif ((now >= ds && now < de)); then
    WIN=day; end=$de; SYS=(--set system.low_priority=true --set system.torch_threads=4)
  else
    WIN=night; end=$ds; ((now >= de)) && end=$(date -d "tomorrow ${DAY_START:0:2}:${DAY_START:2:2}" +%s)
    SYS=(--set system.low_priority=false --set system.torch_threads=8)
  fi
  LEFT=$(python -c "print(max(1.0, round(($end - $now) / 60, 1)))")
}

nvidia-smi --query-gpu=timestamp,utilization.gpu,temperature.gpu,power.draw,clocks.sm,memory.used \
  --format=csv -l 30 >> "${RUN}_gpu.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT

say "supervising $RUN: target step $MAXS, compile requested=$WANT_COMPILE, args: ${EXTRA[*]}"
fails=0; eager_until=-1
while true; do
  probe || { say "probe failed"; exit 1; }
  if ((STEP >= MAXS)); then say "done at step $STEP"; break; fi
  window
  RES=(); ((STEP >= 0)) && RES=(--resume)
  if ((WANT_COMPILE && STEP >= eager_until)); then
    MODE=(--set train.compile=true); MIN=$LEFT; tag=compiled
  else
    MODE=(--set train.compile=false); tag=eager; MIN=$LEFT
    ((WANT_COMPILE)) && MIN=$(python -c "print(min($LEFT, $EAGER_MIN))")
  fi
  start=$STEP; lines=$(wc -l < "$LOG" 2>/dev/null || echo 0)
  say "start $WIN/$tag from checkpoint step $start for $MIN min"
  "${TR[@]}" "${RES[@]}" "${SYS[@]}" "${MODE[@]}" --set train.max_minutes="$MIN" >> "$LOG" 2>&1
  rc=$?
  probe || { say "probe failed"; exit 1; }
  say "exit rc=$rc, checkpoint step $start -> $STEP; $(grep 'eval step' "$LOG" | tail -1)"
  if ((rc == 0)); then fails=0; continue; fi
  last_logged=$(tail -n +"$((lines + 1))" "$LOG" | grep -oP '^step \K[0-9]+' | tail -1)
  if ((STEP > start)); then fails=0; else fails=$((fails + 1)); fi
  if ((fails >= MAX_FAILS)); then say "$fails consecutive failed launches without progress; stopping"; tail -5 "$LOG" | tee -a "$SUP"; exit 1; fi
  ((EAGER_FALLBACK)) || { say "restarting $tag from the latest checkpoint"; continue; }
  [[ $tag == eager ]] && say "failed in eager mode too (not the known compile bug?)"
  eager_until=$(( ${last_logged:-$STEP} + 1 ))
  ((eager_until <= STEP)) && eager_until=$((STEP + 1))
  say "eager until a checkpoint passes step $eager_until"
done
