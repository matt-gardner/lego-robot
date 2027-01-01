#!/bin/bash
# RL + lessons without end (coordinator, Dec 30 15:2xZ): the 40 fixed tasks x 4 every 4 cycles, the 106 about every 3 hours in the same break. usage: rl_on.sh NAME WEIGHTS LESSONS-STATE LESSONS-A-CYCLE      (paths below outputs) Goes on where it broke off.
# For a 106: echo SERVER > eval-server (a fresh one-use server); it is played at the next break once 3 h have passed since the last. New corrections: change CORRECTIONS in rl-options.sh, it is read before every 4 cycles. To end it: touch outputs/NAME/STOP (after the cycle).
cd "$(dirname "$0")"; . ./env.sh; N=$1; FROM=$2; LESSONS=$3; STEPS=$4; O="$LEGO_ROOT/outputs/$N"; P="$LEGO_PLANNER/other-commands"; mkdir -p "$O"
cycles() { [ -s "$O/log.jsonl" ] && tail -1 "$O/log.jsonl" | jq .update || echo 0; }
[ -e "$O/STOP" ] && rm "$O/STOP"; say "RL ON: $N from $FROM, $STEPS lessons a cycle, after cycle $(cycles)"
while true; do
  [ -e "$O/STOP" ] && { say "RL ON STOPPED after cycle $(cycles)"; exit 1; }
  T=$(( $(cycles) / 4 * 4 + 4 )); tries=0
  while [ "$(cycles)" -lt "$T" ]; do
    [ -e THERMAL-STOP ] && { say "RL ON STOPS: heat"; exit 1; }; B=$(cycles)
    ( . ./rl-options.sh; C=$CORRECTIONS; unset SFT_RATE IMAGE_RATE UPRIGHT_TURNED; export CYCLE_WORKERS=4 CYCLE_CACHE=9e9; . ./rl-test-options.sh; [ -s rl-test-lessons.sh ] && . ./rl-test-lessons.sh
      export NAME=$N WEIGHTS=$FROM HEAD=$FROM/mask_head.pt LESSONS_FROM=$LESSONS TASKS_FROM="$LEGO_ROOT/outputs/rl-test-1/state.pt" CORRECTIONS=$C SERVER=${RL_SERVER:-rl-13-train} STARTS="$W/rl-starts-on.json" REST_SHARE=.7 KEEP=4 SEED=9 HOMEWARD=.25 PUSH_PANEL=1 RENDERER_BYTES=4e9 LESSON_CACHE=8e9  # Cycle 5 of the test still peaked at 36.1 GB.
      bash rl_run.sh "$T" "$STEPS" )
    tail -$(( $(cycles) - B )) "$O/log.jsonl" 2>/dev/null | jq -c '{cycle:.update,success,kinds,applied,passes:[.passes[]|[.change_mean,.ratio_outside_clip,.taken_back]],rl:.change_mean,lessons:.lessons_moved,mean:[.panel_mean.closes_on_time,.panel_mean.turn_share,.panel_mean.push.short_comes_back],minutes:(.update_s/60|round),footprint_gb}'
    [ -e "$O/STOP" ] && { say "RL ON HELD OR STOPPED after cycle $(cycles)"; exit 1; }
    [ "$(cycles)" -gt "$B" ] && tries=0 || { tries=$((tries + 1)); say "no finished cycle ($tries): $(grep -v render_worker "$N.log" | tail -3 | cut -c1-300)"; [ $tries -ge 3 ] && { say "RL ON GIVES UP"; exit 1; }; sleep 20; }
  done
  M="$N-measure-$T"; mkdir -p "$P/$M"; [ -e "$P/$M/STARTS.json" ] || cp "$P/rl-measure-1/STARTS.json" "$P/$M/STARTS.json"
  if [ ! -e "$P/$M/attempts/CLOSED" ]; then
    ( export RECORDINGS="$P/rl-starts-1/data"; unset SEED STARTS NAME AHEAD KEEP EACH WEIGHTS HEAD; rm -f rollouts_over; SLOTS=24 WORKERS=4 MOST=16 LIMIT=34 bash play_round.sh "$M" "${RL_SERVER:-rl-13-train}" "$N/weights-$T" 40 ) >> rl-test-measures.log 2>&1
    if [ -e "$P/$M/attempts/CLOSED" ]; then "$PY" rl_measure.py rl-measure-1 "$M"; else say "MEASUREMENT $M FAILED, the run goes on"; fi
  fi
  if [ -s eval-server ] && [ $(( $(date +%s) - $(cat last-106 2>/dev/null || echo 0) )) -ge 10000 ]; then
    S=$(cat eval-server); mv eval-server eval-server-used; bash test106.sh "$N-u$T" "$N/weights-$T" "$S" "$N/evaluations.jsonl" "$T" 2>&1 | grep -v -e jitc -e objc | cut -c1-260; date +%s > last-106
    R=$(jq -s '[.[]|select(.success)]|length' "validation/$N-u$T-exact/attempts.jsonl" 2>/dev/null); [ "${R:-0}" -ge 80 ] || { say "RL ON STOPS: the 106 is ${R:-not played}"; exit 6; }
  fi
done
