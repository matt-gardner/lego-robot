#!/bin/bash
# After the RL test, by itself (agreed with the coordinator, Dec 30 15:2xZ): the 106 with rl-test-1/weights-5, a block of 100 to 200 lessons with rl35 (pushes a third), the 40 tasks again, then RL + lessons without end (rl_on.sh). usage: go_on.sh
# Stops, to be decided by hand: measurement 3 under 75, a 106 under 80, closing or turning falling in the block.
cd "$(dirname "$0")"; . ./env.sh; P="$LEGO_PLANNER/other-commands"; O="$LEGO_ROOT/outputs"; won() { jq -s '[.[]|select(.success)]|length' "$P/$1/attempts/attempts.jsonl"; }
until [ -e "$P/rl-measure-3/attempts/CLOSED" ] && ! pgrep -f "bash rl_test.sh night-1/weights-1500-mean" > /dev/null; do [ -e go-on-OFF ] && { say "called off"; exit 0; }; sleep 3; done
"$PY" clean_1400.py measure-3 go; "$PY" rl_measure.py rl-measure-1 rl-measure-2 rl-measure-3
[ "$(won rl-measure-3)" -ge 75 ] || { say "GOES ON BY HAND: measurement 3 is $(won rl-measure-3), under 75"; exit 5; }
bash test106.sh rl-test-1-u5 rl-test-1/weights-5 sft-eval-28 rl-test-1/evaluations.jsonl 5 2>&1 | grep -v -e jitc -e objc | cut -c1-260; T=$(jq -s '[.[]|select(.success)]|length' validation/rl-test-1-u5-exact/attempts.jsonl); date +%s > last-106
[ "${T:-0}" -ge 80 ] || { say "STOP: the 106 is ${T:-not played}"; exit 6; }
while pgrep -f "bash build_next.sh 37" > /dev/null; do say "waits for rl37"; sleep 30; [ -e go-on-OFF ] && exit 0; done; say "the block learns from $(. ./rl-options.sh; echo "$CORRECTIONS")"
N=lessons-2; mkdir -p "$O/$N"; $PY -W ignore push_panel.py before=rl-test-1/weights-5 2>&1 | grep "before {" | tee "$N-push-before.txt" | cut -c1-330
$PY cool.py heat-play.jsonl > /dev/null & H=$!; trap 'kill $H 2>/dev/null' EXIT
block() {  # UNTIL STEP
  ( . ./rl-options.sh; unset SFT_RATE IMAGE_RATE UNTIL; export WEIGHTS=rl-test-1/weights-5 HEAD=rl-test-1/weights-5/mask_head.pt LESSONS_FROM=rl-test-1/state.pt STEPS=$1 FIRST_RATE=5e-6 FIRST=100000 ENCODER_PART=.1 MEAN_STEPS=30 KEEP="100 200" SEED=7
    export CORRECTION_WORKERS=2 TURNS_LIVE=2 LESSONS_AHEAD=8 TURNS_AHEAD=8 MIX_WEIGHTS='{"ordinary": 0.7, "corrections": 0.95, "turn": 0.65, "push": 0.3}'
    $PY -W ignore lessons.py "$O/$N" 2>&1 | grep --line-buffered -v -e objc -e jitc >> "$N.log" )
  tail -1 "$O/$N/log.jsonl" | jq -c '{step,closing:.panel_mean.closes_on_time,turning:.panel_mean.turn_share,push:(.panel_mean.push|del(.parts)),raw:[.panel.closes_on_time,.panel.turn_share],footprint_gb,drawn:(.drawn_a_step|with_entries(select(.key|test("push|short|home"))))}'; }
say "block of 100 lessons"; block 100
ok() { tail -1 "$O/$N/log.jsonl" | jq -e "(.step==$1) and .panel_mean.closes_on_time>=.77 and .panel_mean.turn_share>=.35" > /dev/null; }
ok 100 || { say "STOP: closing or turning fell in the block, or it broke off"; exit 7; }; S=100
if tail -1 "$O/$N/log.jsonl" | jq -e '.panel_mean.push.short_comes_back<.2' > /dev/null; then say "the hand still comes back in under 20%: 100 more"; block 200; ok 200 && S=200 || say "step 200 is not used: closing or turning fell"; fi
( . ./rl-test-options.sh; export RECORDINGS="$P/rl-starts-1/data"; unset SEED STARTS NAME AHEAD KEEP EACH WEIGHTS HEAD; mkdir -p "$P/rl-measure-4"; [ -e "$P/rl-measure-4/STARTS.json" ] || cp "$P/rl-measure-1/STARTS.json" "$P/rl-measure-4/STARTS.json"
  rm -f rollouts_over; SLOTS=24 WORKERS=4 MOST=16 LIMIT=34 bash play_round.sh rl-measure-4 rl-13-train "$N/weights-$S-mean" 40 ) >> rl-test-measures.log 2>&1
[ -e "$P/rl-measure-4/attempts/CLOSED" ] || { say "MEASUREMENT rl-measure-4 FAILED"; exit 8; }
"$PY" clean_1400.py measure-4 go; "$PY" rl_measure.py rl-measure-1 rl-measure-3 rl-measure-4
kill $H 2>/dev/null
if [ "$(won rl-measure-4)" -ge 75 ]; then say "RL goes on from the block, step $S"; exec bash rl_on.sh rl-on-1 "$N/weights-$S-mean" "$N/state.pt" 10
else say "the block cost the gain: RL goes on from rl-test-1/weights-5 with 15 lessons a cycle"; exec bash rl_on.sh rl-on-1 rl-test-1/weights-5 rl-test-1/state.pt 15; fi
