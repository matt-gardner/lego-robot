#!/bin/bash
# After slot.sh: the 106 with NEW seeds (2000 and 3000 on instead of 0 and 1000 on), the same for both, first the winner, then R3 (coordinator, 03:02Z). Nothing begins that cannot end by LAST. usage: new_seeds.sh LOG
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh
at() { date -j -u -f "%Y-%m-%d %H:%M:%S" "2026-12-28 $1" +%s; }
until grep -q "TESTS DONE" "$1"; do [ $(date +%s) -ge $(at 03:52:00) ] && { say "NO TIME: the 148 is not over"; exit; }; sleep 2; done
$PY -W ignore validate.py compare validation/dagger3-exact validation/clean-control 2>/dev/null; $PY -W ignore validate.py compare validation/dagger3-exact validation/steps150-exact 2>/dev/null; $PY -W ignore validate.py compare validation/dagger3-exact validation/dagger2-exact 2>/dev/null
. ./test-servers.sh; rm -f rollouts_off rollouts_finish; touch rollouts_go; $PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
for one in clean=clean-corrections/training/averaged dagger3=dagger-3/training/averaged; do
  [ -e THERMAL-STOP ] && { say "stopped by heat"; break; }; gpu_busy && { say "GPU busy"; break; }
  [ $(date +%s) -ge $(at 03:52:30) ] && { say "no time for $one"; break; }
  O="$W/validation/${one%%=*}-seeds2"; say "=== the 106, new seeds, $one"
  SEED_SHIFT=2 SLOTS=$TEST_SLOTS WEIGHTS=${one#*=} CODE="$CODES/code-seen" WORKERS=1 MOST=8 LIMIT=11 TOLD='{}' nice -n 5 $PY -W ignore validate.py play "$O" "$E/$EVAL_SERVER" > "play-${one%%=*}-seeds2.log" 2>&1 & V=$!
  while kill -0 $V 2>/dev/null; do [ $(date +%s) -ge $(at 03:57:00) ] && { say "OUT OF TIME"; kill $V; sleep 5; }; sleep 1; done
  wc -l "$O/attempts.jsonl"; grep -E "106 of|error:|Error|refused" "play-${one%%=*}-seeds2.log" | tail -3
done
$PY -W ignore validate.py compare validation/clean-seeds2 validation/clean-exact 2>/dev/null
$PY -W ignore validate.py compare validation/dagger3-seeds2 validation/clean-seeds2 2>/dev/null
if [ $(date +%s) -lt $(at 03:55:00) ]; then  # R3's plans on the 157 states, for 21f1f7ff (~75 s).
  DUMP="$LEGO_PLANNER/results/r1-compare/plans-157-R3.npz" $PY -W ignore closing_check.py play R3-150=dagger-3/training/kept/014533/averaged R3-450=dagger-3/training/averaged > plans-157-R3.txt 2>/dev/null; ls -l "$LEGO_PLANNER/results/r1-compare/plans-157-R3.npz"; fi
say "NEW SEEDS DONE"; gpu_busy
