#!/bin/bash
# The pause between two sets (Dec 31): C-1 saves and stops, its restarting script is held (SIGSTOP), the fair measure of "too early" and the first round of loop plays run, then it goes on with the new set.
# usage: pause_c1.sh PID-of-night_run.sh N     Goes on in any case, whatever fails here.
cd "$(dirname "$0")"; . ./env.sh; B=$1; O="$LEGO_ROOT/outputs/c-1"
N=$2  # The set's last steps (CPU) may still be running: the pause overlaps with them, and C-1 goes on only when the set is in the options.
ps -o command= -p "$B" | grep -q "night_run.sh c-1" || { say "$B is not night_run.sh c-1"; exit 1; }
export LEGO_ROOT LEGO_PLANNER CODES PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:." PYTORCH_ENABLE_MPS_FALLBACK=0
goes_on() {  # Until 20:50Z instead of 20:30Z (coordinator): the held script knows only the old end, so it is ended and begun anew; began.json keeps the course of the rates.
  for i in $(seq 180); do grep -q "IN OPTIONS rl$N" "build-next-$N.log" && break; [ "$i" = 1 ] && say "waits for set $N"; sleep 5; done
  kill -TERM "$B"; kill -CONT "$B"; for i in $(seq 20); do kill -0 "$B" 2>/dev/null || break; sleep 1; done; kill -0 "$B" 2>/dev/null && { say "$B does not end"; return; }
  unset PYTHONPATH WEIGHTS RECORDINGS KEEP_STATES PUSH_PANEL; say "C-1 GOES ON until 20:50Z"; bash train_c.sh c-1 night-3/weights-3280-mean "2026-12-31 20:50"; }
trap goes_on EXIT
L=$(pgrep -f "[^ ]*/venv/bin/python -W ignore lessons.py $O" | head -1); say "stopping lessons $L"; kill -STOP "$B"; touch "$O/STOP"
while [ -n "$L" ] && kill -0 "$L" 2>/dev/null && [ "$(ps -o stat= -p "$L" | cut -c1)" != Z ]; do sleep 1; done; say "saved, step $(tail -1 "$O/log.jsonl" | jq .step)"
PUSH_PANEL=0 "$PY" -W ignore too_early.py night-3/weights-3280-mean c-1/weights-150-mean 2>&1 | grep -v -e objc -e jitc | tail -4 | cut -c1-900
export WEIGHTS=c-1/weights-150-mean RECORDINGS="$LEGO_PLANNER/other-commands/rl-starts-1/data" ENGINE_SHA256=f6164ab7edd425a379d917fa009eeccc39532d7e05b83bc8e81cb709847baf9e KEEP_STATES=0
"$PY" -W ignore test_loop_play.py loop-rc6 2>&1 | grep -v -e objc -e jitc | tail -25 | cut -c1-1500
F=$(grep -o "'fault': '[0-9.]*" "pause-c1.log" | tail -1 | sed "s/.*'//"); say "fault share of the running mean: ${F:-unknown} %"
[ -n "$F" ] && [ "$(echo "$F < 2" | bc)" = 1 ] && { echo 'export ACT_NOW=1  # Dec 31: measured fairly (too_early.py) the running mean closes too early in under 2%; the brake is off again (coordinator).' >> rl-options.sh; say "ACT_NOW 1 again"; }
