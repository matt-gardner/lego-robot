#!/bin/bash
# The night run: the lessons at a higher rate, by the clock, kept going without anybody. usage: night_run.sh NAME WEIGHTS-BELOW-OUTPUTS UNTIL(YYYY-MM-DD HH:MM UTC)
# New corrections: build the set, then touch outputs/NAME/STOP: it saves and begins again by itself with what rl-options.sh says. To end it: touch outputs/NAME/END and STOP.
# The guard (coordinator, Dec 30 02:55Z): the panel of the running mean low twice running: back to the save before, half the rate, turned scenes 35%. A second time: it ends, and the RL test is next.
cd "$(dirname "$0")"; . ./env.sh; N=$1; O="$LEGO_ROOT/outputs/$N"; mkdir -p "$O"; rm -f "$O/STOP" "$O/END"
CODE=$(bash commit_code.sh "Code at the start of $N" 2>/dev/null | tail -1); [ ${#CODE} = 40 ] || { say "the code is not on origin: no start (Matt, Jan 1)"; exit 1; }; say "CODE helper/training-loop $CODE" | tee -a "$N.log"
pgrep -f "/venv/bin/python (-W ignore )?(rl_sft|fast_mix2|lessons|loop).py " > /dev/null && { say "another one of mine runs"; exit 1; }
[ -s "$LEGO_ROOT/outputs/$2/model.pt" ] && [ -s "$LEGO_ROOT/outputs/$2/mask_head.pt" ] || { say "no weights $2"; exit 1; }
export WEIGHTS=$2 HEAD=$2/mask_head.pt UNTIL=$(date -j -u -f "%Y-%m-%d %H:%M:%S" "$3:00" +%s) HOLD=${HOLD_C:-.4} ENCODER_PART=${ENCODER_PART:-.1} SAVE_EVERY=3600 KEEP="${KEEP:-150 600}"
$PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT; FAILS=0
while [ "$(date +%s)" -lt "$UNTIL" ]; do
  [ -e THERMAL-STOP ] && { say "NIGHT OFF: heat" | tee -a "$N.log"; exit 1; }
  . ./rl-options.sh; unset SFT_RATE IMAGE_RATE; export CORRECTION_WORKERS=2 TURNS_LIVE=2 LESSONS_AHEAD=8 TURNS_AHEAD=8 SEED=${NIGHT_SEED:-3} MEAN_STEPS=${MEAN_C:-400}
  if [ -e "$O/went-back" ]; then export PEAK=1.5e-5 LAST=2.5e-6 MIX_WEIGHTS='{"ordinary": 0.795, "corrections": 0.595, "turn": 0.91, "push": 0.3}'
  elif [ -n "$COURSE_WEIGHTS" ]; then export PEAK=${COURSE_PEAK:-3e-5} LAST=${COURSE_LAST:-5e-6} MIX_WEIGHTS="$COURSE_WEIGHTS"
  else export PEAK=3e-5 LAST=5e-6 MIX_WEIGHTS='{"ordinary": 0.886, "corrections": 0.686, "turn": 0.728, "push": 0.3}'; fi  # Turned scenes 28% (35% after going back), from the ordinary windows and the corrections in equal parts.
  NOW=$(bash commit_code.sh "Code at a new beginning of $N" 2>/dev/null | tail -1); [ ${#NOW} = 40 ] && CODE=$NOW || say "ORIGIN NOT REACHED, last pushed code: $CODE" | tee -a "$N.log"; say "CODE helper/training-loop $CODE" | tee -a "$N.log"  # A run that is under way goes on without the network.
  rm -f "$O/STOP"; B=$(tail -1 "$O/log.jsonl" 2>/dev/null | jq .step); say "night run $N from $2 until $3 UTC, $CORRECTIONS, $PEAK -> $LAST, $MIX_WEIGHTS, after step ${B:-0}" | tee -a "$N.log"
  $PY -W ignore loop.py "$O" 2>&1 | grep --line-buffered -v -e objc -e jitc >> "$N.log"
  A=$(tail -1 "$O/log.jsonl" 2>/dev/null | jq .step)
  if [ -e "$O/HELD" ]; then
    if [ -e "$O/went-back" ]; then say "NIGHT HELD FOR THE SECOND TIME: $(cat "$O/HELD")" | tee -a "$N.log"; exit 1; fi
    [ -s "$O/state-previous.pt" ] && { mv "$O/state.pt" "$O/state-low.pt"; ln "$O/state-previous.pt" "$O/state.pt"; } || { mv "$O/state.pt" "$O/state-low.pt" 2>/dev/null; say "no earlier save: begins again" | tee -a "$N.log"; }
    mv "$O/HELD" "$O/went-back"; say "NIGHT WENT BACK one save: $(cat "$O/went-back")" | tee -a "$N.log"; continue
  fi
  [ -e "$O/END" ] && break
  if [ -e "$O/STOP" ] || [ "${A:-0}" -gt "${B:-0}" ]; then FAILS=0; else FAILS=$((FAILS + 1)); say "ENDED WITHOUT A LOGGED STEP ($FAILS in a row): $(grep -v -e '^$' -e render_worker "$N.log" | tail -2 | cut -c1-300)" | tee -a "$N.log"; [ $FAILS -ge 3 ] && { say "NIGHT GIVES UP" | tee -a "$N.log"; exit 1; }; fi
  sleep 5
done
say "NIGHT RUN OVER" | tee -a "$N.log"
