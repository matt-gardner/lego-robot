# The 29-pile test (evaluation only, 285 starts), told exactly: converted G, then the new model, same seeds. Off the GPU by 02:58Z. usage: test29.sh SERVER NAME=WEIGHTS ...
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh; S="$E/$1"; shift
T="$LEGO_PLANNER/other-commands/EVALUATION-ONLY-test-29-piles"; END=$(date -j -u -f "%Y-%m-%d %H:%M" "${UNTIL:-2026-12-27 02:58}" +%s)
[ -d "$S" ] && [ ! -e "$S/STOPPED" ] || { say "no server $S"; exit 1; }  # ready.npz goes with the first greeting.
[ "$(shasum -a 256 "$T/TEST.json" | cut -c1-8)" = 8beb226c ] || { say "another test list"; exit 1; }
rm -f rollouts_off rollouts_finish; touch rollouts_go; $PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
export STARTS="$T/TEST.json" RECORDINGS="$T/data" CODE="$CODES/code-seen" SLOTS=${SLOTS:-24} WORKERS=1 MOST=8 LIMIT=11 TOLD='{}'
for one in "$@"; do
  [ -e THERMAL-STOP ] && { say "stopped by heat"; break; }
  gpu_busy && { say "GPU busy"; break; }
  [ $(date +%s) -ge $((END - 240)) ] && { say "no time for $one"; break; }
  export WEIGHTS=${one#*=}; O="$W/validation/test29-${one%%=*}"; say "=== $one"
  nice -n 5 $PY -W ignore validate.py play "$O" "$S" > "test29-${one%%=*}.log" 2>&1 & V=$!
  while kill -0 $V 2>/dev/null; do [ $(date +%s) -ge $END ] && { say "OUT OF TIME"; kill $V; sleep 5; }; sleep 2; done
  grep -E "attempts,|error:|Error|refused|ready" "test29-${one%%=*}.log" | tail -4; wc -l "$O/attempts.jsonl"
done
say "TEST29 OFF"; gpu_busy; date -u
