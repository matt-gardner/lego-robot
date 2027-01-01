# The winner once more on the same 106, with the code, server and slots of dagger-1's test. Waits for the paused 148 to end.
cd "$(dirname "$0")"; W=$PWD; . ./env.sh
while pgrep -f "bash slot.sh dagger-1" > /dev/null; do sleep 1; done
gpu_busy && { say "GPU busy"; exit 1; }
rm -f rollouts_off rollouts_finish; touch rollouts_go; $PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
. ./test-servers.sh; say "=== CONTROL: the 106, clean-corrections, on $EVAL_SERVER, $TEST_SLOTS slots"
( export SLOTS=$TEST_SLOTS WEIGHTS=clean-corrections/training/averaged CODE="$CODES/code-seen" WORKERS=1 MOST=8 LIMIT=11 TOLD='{}'; nice -n 5 $PY -W ignore validate.py play "$W/validation/clean-control" "$E/$EVAL_SERVER" > play-control.log 2>&1 )
grep -E "106 of|error:|Error|refused|times" play-control.log
for other in clean-exact dagger1-exact; do $PY -W ignore validate.py compare validation/clean-control validation/$other 2>/dev/null; done
say "CONTROL DONE"
