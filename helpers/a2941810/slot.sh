# The slot from ~09:30Z: training, the 106, the 29 piles. The model's own attempts (heaps.sh) are started by hand after the result. usage: slot.sh NAME SHORT       e.g. slot.sh look-first-and-clean lookfirst
# Everything off the GPU by 12:13Z. A step that cannot end in time does not begin.
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh; N=$1; K=$2; X="$LEGO_ROOT/outputs"; T="$X/$N/training"
at() { date -j -u -f "%Y-%m-%d %H:%M" "${DAY:-2026-12-27} $1" +%s; }
[ -e "$X/$N/prepared.json" ] && [ ! -e "$T/sft_training.json" ] || { say "not staged, or begun already"; exit 1; }
rm -f run-next.log; bash run_next.sh run $N > run-next.log 2>&1 & R=$!
while kill -0 $R 2>/dev/null; do [ $(date +%s) -ge $(at ${TRAIN_UNTIL:-23:25}) ] && [ ! -e "$T/STOP" ] && { say "OUT OF TIME: the run saves and stops"; echo "out of time" > "$T/STOP"; }; sleep 3; done
tail -1 run-next.log; $PY run_state.py $N | grep -v "^  "
[ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }
TESTED=$N/training/averaged
if [ -n "${CLOSING:-}" ] && [ ! -e "CLOSING-STOP-$N" ] && [ -e "$T/averaged/model.pt" ]; then  # The last check before the tests, on training piles.
  say "closing check"; $PY -W ignore closing_check.py play winner=clean-corrections/training/averaged new=$TESTED 2>/dev/null | tee "closing-$N-end.txt"; fi
if [ -e "CLOSING-STOP-$N" ]; then TESTED=$(cat "CLOSING-STOP-$N"); say "the closing check stopped the run; tests: $TESTED"; [ "$TESTED" = none ] && exit 1; fi
[ -e "$X/$TESTED/model.pt" ] || { say "NO AVERAGE"; tail -5 run-next.log | cut -c1-300; exit 1; }
gpu_busy && { say "GPU busy"; exit 1; }
rm -f rollouts_off rollouts_finish; touch rollouts_go; $PY cool.py heat-play.jsonl & H=$!
. ./test-servers.sh; export SLOTS=$TEST_SLOTS; say "=== the 106, $N, told exact, on $EVAL_SERVER, $SLOTS slots"
( export WEIGHTS=$TESTED CODE="$CODES/code-seen" WORKERS=1 MOST=8 LIMIT=11 TOLD='{}'; nice -n 5 $PY -W ignore validate.py play "$W/validation/$K-exact" "$E/$EVAL_SERVER" > "play-$K.log" 2>&1 ); kill $H
grep -E "106 of|error:|Error|refused" "play-$K.log"
for other in clean-exact exactg-exact G-old; do $PY -W ignore validate.py compare validation/$K-exact validation/$other 2>/dev/null; done
. ./test-servers.sh; export SLOTS=$TEST_SLOTS; say "=== the 29 piles, grasps, whole and beside, on $TEST_SERVER, $SLOTS slots"
COMMANDS=grasp TEST_KINDS="whole beside" UNTIL="${DAY:-2026-12-27} ${TEST_UNTIL:-23:55}" bash test29.sh $TEST_SERVER $K=$TESTED
grep -c "error:" "test29-$K.log" | sed 's/$/ attempts lost to errors (they are missing, not failed)/'
$PY -W ignore kinds29.py $K clean
say "TESTS DONE"; date -u
