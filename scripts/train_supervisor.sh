#!/bin/bash
# Long-run supervisor for roboichi.train.pretrain (run inside WSL from the repo root).
#
#   scripts/train_supervisor.sh NAME [extra trainer args...]
#
# - Day/night resources: 08:00-17:30 local runs with system.low_priority=true, torch_threads=4; the rest of the day
#   with low_priority=false, torch_threads=8. Each window is one trainer process with max_minutes set to the window
#   end; the trainer checkpoints on timeout and the next window resumes (system.* and max_minutes are free on resume).
# - Compile-crash guard: torch.compile has a reproducible, batch-shape-specific CUDA "unknown error" in an inductor
#   kernel (docs/plans/tuning_results.md §10.5). On a non-zero exit, resume from the last checkpoint in eager mode
#   (train.compile=false) for EAGER_MIN minutes, which carries the run past the bad batch, then go back to compiled.
#   Stops after MAX_FAILS consecutive failures that make no checkpoint progress.
# - Done when the latest checkpoint reaches train.max_steps (read from the run's config.json).
set -u
NAME=$1; shift
EXTRA=("$@")
DAY_START=${DAY_START:-0800}; DAY_END=${DAY_END:-1730}
EAGER_MIN=${EAGER_MIN:-60}; MAX_FAILS=${MAX_FAILS:-4}
RUN=runs/$NAME; LOG=runs/$NAME.log; SUP=runs/$NAME.supervisor.log
. .venv/bin/activate
mkdir -p runs

say() { echo "$(date '+%F %T') $*" | tee -a "$SUP"; }
last_step() { ls -d "$RUN"/ckpt_* 2>/dev/null | sed -E 's/.*ckpt_0*([0-9]+)_.*/\1/' | sort -n | tail -1; }
max_steps() { python -c "import json;print(json.load(open('$RUN/config.json'))['train']['max_steps'])"; }
# minutes until the end of the current resource window, and that window's system settings
window() {
  local now h m mins day_s day_e
  now=$(date +%H%M); h=$((10#${now:0:2})); m=$((10#${now:2:2})); mins=$((h * 60 + m))
  day_s=$((10#${DAY_START:0:2} * 60 + 10#${DAY_START:2:2})); day_e=$((10#${DAY_END:0:2} * 60 + 10#${DAY_END:2:2}))
  if ((mins >= day_s && mins < day_e)); then
    WIN=day; LEFT=$((day_e - mins)); SYS=(--set system.low_priority=true --set system.torch_threads=4)
  else
    WIN=night; LEFT=$(( (day_s - mins + 1440) % 1440 )); SYS=(--set system.low_priority=false --set system.torch_threads=8)
  fi
  ((LEFT < 5)) && LEFT=5
}

nvidia-smi --query-gpu=timestamp,utilization.gpu,temperature.gpu,power.draw,clocks.sm,memory.used \
  --format=csv -l 30 >> "runs/${NAME}_gpu.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT

fails=0; eager=0; prev=""
while true; do
  step=$(last_step)
  if [[ -n "$step" && -f "$RUN/config.json" ]] && ((step >= $(max_steps))); then say "done at step $step"; break; fi
  window
  RES=(); [[ -n "$step" ]] && RES=(--resume)
  if ((eager)); then MODE=(--set train.compile=false); MIN=$EAGER_MIN; ((MIN > LEFT)) && MIN=$LEFT; tag=eager
  else MODE=(--set train.compile=true); MIN=$LEFT; tag=compiled; fi
  say "start $WIN/$tag from step ${step:-0} for ${MIN} min"
  python -u -m roboichi.train.pretrain --name "$NAME" "${EXTRA[@]}" "${RES[@]}" "${SYS[@]}" "${MODE[@]}" \
    --set train.max_minutes="$MIN" >> "$LOG" 2>&1
  rc=$?
  now_step=$(last_step)
  say "exit rc=$rc at checkpoint step ${now_step:-none}; $(grep 'eval step' "$LOG" | tail -1)"
  if ((rc == 0)); then fails=0; eager=0; prev=$now_step; continue; fi
  [[ "$now_step" != "$prev" ]] && fails=0
  fails=$((fails + 1)); prev=$now_step
  if [[ -z "$now_step" ]]; then say "failed before the first checkpoint; stopping"; exit 1; fi
  if ((fails >= MAX_FAILS)); then say "$fails consecutive failures without progress; stopping"; exit 1; fi
  ((eager)) && say "failed in eager mode too (not the compile bug?)"
  eager=1
done
