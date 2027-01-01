# The places with the piece in hand (evaluation only, 86 starts on 27 of the 29 piles), told exactly. usage: test_hand.sh SERVER NAME=WEIGHTS ...      UNTIL="2026-12-27 HH:MM" (UTC)
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh; S="$E/$1"; shift
T="$LEGO_PLANNER/other-commands/EVALUATION-ONLY-test-29-piles-in-hand"; END=$(date -j -u -f "%Y-%m-%d %H:%M" "${UNTIL:-2026-12-27 23:55}" +%s)
[ -d "$S" ] && [ ! -e "$S/STOPPED" ] || { say "no server $S"; exit 1; }
[ "$(shasum -a 256 "$T/TEST.json" | cut -c1-8)" = a79f0147 ] || { say "another test list"; exit 1; }
rm -f rollouts_off rollouts_finish; touch rollouts_go; $PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
export STARTS="$T/TEST.json" RECORDINGS="$T/data" CODE="$CODES/code-seen" SLOTS=24 WORKERS=1 MOST=8 LIMIT=11 TOLD='{}'
for one in "$@"; do
  [ -e THERMAL-STOP ] && { say "stopped by heat"; break; }
  gpu_busy && { say "GPU busy"; break; }
  [ $(date +%s) -ge $((END - 240)) ] && { say "no time for $one"; break; }
  export WEIGHTS=${one#*=}; O="$W/validation/hand-${one%%=*}"; say "=== in hand: $one"
  nice -n 5 $PY -W ignore validate.py play "$O" "$S" > "hand-${one%%=*}.log" 2>&1 & V=$!
  while kill -0 $V 2>/dev/null; do [ $(date +%s) -ge $END ] && { say "OUT OF TIME"; kill $V; sleep 5; }; sleep 2; done
  grep -E "attempts,|error:|Error|refused|ready" "hand-${one%%=*}.log" | tail -4; $PY -W ignore hand_ends.py "${one%%=*}"
done
say "HAND TEST OFF"; gpu_busy; date -u
