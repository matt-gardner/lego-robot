# The validation attempts, one block after another. usage: validate.sh SERVER BLOCK...   (blocks: check old grasp place push view)
# Give way: rollouts_off; end: rollouts_finish. Finished attempts stay; started again it goes on where it was.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . $W/env.sh; S="$E/$1"; shift
[ "$(cat "$D/.lego-data-root" 2>/dev/null)" = "lego-robot-data on App Storage" ] || { say "$D is not marked as the data root"; exit 1; }
pgrep -f "^[^ ]*python[^ ]* .*(train_rl.py|so101.train_entity_sim|rollouts.py play|validate.py play)" > /dev/null && { say "a trainer or player is running already"; exit 1; }
[ ! -e "$S/STOPPED" ] || { say "the server has ended"; exit 1; }
export CODE=/Users/matt/lego-robot-play  # Reads weights of the corrections run; the older checkout cannot.
export SLOTS=${SLOTS:-24} WORKERS=${WORKERS:-1} MOST=${MOST:-8} LIMIT=${LIMIT:-11}
export AHEAD=$W/wide-starts.json
K=original-entity-sft-256-k/training NEW=entity-sft-corrections-1/training/kept/012363
cd $W
# The Gallery's rule: below 30% free memory everything is given back until rollouts_off is removed by hand.
( while sleep 4; do f=$(memory_pressure | awk '/free percentage/{print $NF+0}'); [ "$f" -lt 30 ] && [ ! -e rollouts_off ] && { say "only $f% free: gives everything back"; touch rollouts_off; }; done ) & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
play() { say "=== $1 with $2"; WEIGHTS="$2" nice -n 5 $PY -W ignore validate.py play "$W/validation/$1" "$S" 2>&1 | grep --line-buffered -v -E "objc|RuntimeWarning|^  [a-z].*@"; }
for block in "$@"; do
  [ -e rollouts_finish ] && break
  case $block in
    check) FIRST=6 play old-k-check $K;;
    longer106)  # All 106 with 1.0 s of each plan carried out, both weights; 0.5 s with the same noise is known for both.
      ROWS=31 play old-new-1.0 $NEW; ROWS=31 play old-k-1.0 $K; $PY -W ignore validate.py compare "$W/validation/old-new-1.0" "$W/validation/old-k-1.0" 2>/dev/null;;
    drift-now) STARTS=$W/drift-validation.json COMMANDS=place play drift-validation-012363 $NEW;;
    fair-now) STARTS=$W/fair.json COMMANDS="grasp push" play fair-012363 $NEW;;
    round2)  # Step 670 of round two, the agreed order; same starts and noise as 012363.
      R2=entity-sft-corrections-2-same-model/training
      play r2-old $R2; $PY -W ignore validate.py compare "$W/validation/r2-old" "$W/validation/old-new" 2>/dev/null
      export COMMANDS=place STARTS=$W/drift-validation.json; play r2-drift $R2
      export COMMANDS="grasp push" STARTS=$W/fair.json; play r2-fair $R2
      export COMMANDS=view STARTS=$W/wide-starts.json; play r2-wide $R2; unset STARTS COMMANDS;;
    round2-wide)  # The coordinator's order of 15:47: the 84 wide grasps, the 29 wide pushes from rest, then views while time is left.
      R2=entity-sft-corrections-2-same-model/training
      export COMMANDS=grasp STARTS=$W/wide-starts.json; play r2-wide $R2; $PY -W ignore validate.py compare "$W/validation/r2-wide" "$W/validation/wide-new" 2>/dev/null
      [ -e rollouts_finish ] || { export COMMANDS=push STARTS=$W/wide-pushes-from-rest.json; play r2-wide $R2; }
      [ -e rollouts_finish ] || { export COMMANDS=view STARTS=$W/wide-starts.json; play r2-wide $R2; }; unset STARTS COMMANDS;;
    final)  # The weights after step 1,000 of round two; the coordinator's order of 16:02. Same starts and noise as before.
      F=entity-sft-corrections-2-last-330/training
      play f-old $F; $PY -W ignore validate.py compare "$W/validation/f-old" "$W/validation/old-new" 2>/dev/null
      [ -e rollouts_finish ] || { export COMMANDS=place STARTS=$W/drift-validation.json; play f-drift $F; }
      [ -e rollouts_finish ] || { export COMMANDS=grasp STARTS=$W/wide-starts.json; play f-wide $F; $PY -W ignore validate.py compare "$W/validation/f-wide" "$W/validation/wide-new" 2>/dev/null; }
      [ -e rollouts_finish ] || { export COMMANDS="grasp push" STARTS=$W/fair.json; play f-fair $F; }
      [ -e rollouts_finish ] || { export COMMANDS=push STARTS=$W/wide-pushes-from-rest.json; play f-wide $F; }
      [ -e rollouts_finish ] || { export COMMANDS=view STARTS=$W/wide-starts.json; play f-wide $F; }; unset STARTS COMMANDS;;
    average)  # One candidate fixed beforehand: equal parts of steps 670, 750 and 1,000. The coordinator's order of 16:55.
      A=entity-sft-corrections-2-average-670-750-1000
      play a-old $A; for other in old-new r2-old f-old; do $PY -W ignore validate.py compare "$W/validation/a-old" "$W/validation/$other" 2>/dev/null; done
      [ -e rollouts_finish ] || { export COMMANDS=place STARTS=$W/drift-validation.json; play a-drift $A; }
      [ -e rollouts_finish ] || { export COMMANDS=grasp STARTS=$W/wide-starts.json; play f-wide entity-sft-corrections-2-last-330/training; }; unset STARTS COMMANDS;;
    round3)  # The round with image parts; ROUND3 names the weights below outputs. The coordinator's order of 18:33: the 106 and the unused starts first.
      R3=${ROUND3:?}; export CODE=/Users/matt/lego-robot-play-images
      play r3-old $R3; for other in r2-old old-new; do $PY -W ignore validate.py compare "$W/validation/r3-old" "$W/validation/$other" 2>/dev/null; done
      [ -e rollouts_finish ] || { export COMMANDS=grasp STARTS=$W/wide-starts.json; play r3-wide $R3; $PY -W ignore validate.py compare "$W/validation/r3-wide" "$W/validation/r2-wide" 2>/dev/null; }
      [ -e rollouts_finish ] || { export COMMANDS="grasp push" STARTS=$W/fair.json; play r3-fair $R3; $PY -W ignore validate.py compare "$W/validation/r3-fair" "$W/validation/r2-fair" 2>/dev/null; }
      [ -e rollouts_finish ] || { export COMMANDS=place STARTS=$W/drift-validation.json; play r3-drift $R3; $PY -W ignore validate.py compare "$W/validation/r3-drift" "$W/validation/r2-drift" 2>/dev/null; }; unset STARTS COMMANDS;;
    round4)  # The safe round, picture frozen: the 106 against 670 and k. 21f1f7ff's 90 well-turned starts follow before round4-unused.
      R4=${ROUND4:?}; play r4-old $R4; for other in r2-old old-new; do $PY -W ignore validate.py compare "$W/validation/r4-old" "$W/validation/$other" 2>/dev/null; done
      L="$LEGO_PLANNER/EVALUATION-ONLY-old-test-grasps-r4-$(basename "$R4")"; [ "$(wc -l < "$W/validation/r4-old/attempts.jsonl")" -eq 106 ] && [ ! -e "$L" ] && cp -R "$W/validation/r4-old" "$LEGO_PLANNER/.r4-old-part" && chmod -R u=rwX,go=rX "$LEGO_PLANNER/.r4-old-part" && mv "$LEGO_PLANNER/.r4-old-part" "$L" && say "on the exchange: $L";;
    test-b)  # The short test with 670's pull, its average, on the 106 (coordinator, Dec 26, 03:15); 21f1f7ff's control follows from the exchange.
      TB=test-150-B-weaker-pull/training/averaged; play tb-old $TB; for other in r2-old r4-old; do $PY -W ignore validate.py compare "$W/validation/tb-old" "$W/validation/$other" 2>/dev/null; done
      L="$LEGO_PLANNER/EVALUATION-ONLY-old-test-grasps-test-b-averaged"; [ "$(wc -l < "$W/validation/tb-old/attempts.jsonl")" -eq 106 ] && [ ! -e "$L" ] && cp -R "$W/validation/tb-old" "$LEGO_PLANNER/.tb-old-part" && chmod -R u=rwX,go=rX "$LEGO_PLANNER/.tb-old-part" && mv "$LEGO_PLANNER/.tb-old-part" "$L" && say "on the exchange: $L";;
    more-b)  # B after 450 steps, its average, on the 106; also against its own 150 steps.
      MB=entity-sft-corrections-4-weaker-pull/training/averaged; play mb-old $MB; for other in r2-old tb-old; do $PY -W ignore validate.py compare "$W/validation/mb-old" "$W/validation/$other" 2>/dev/null; done
      L="$LEGO_PLANNER/EVALUATION-ONLY-old-test-grasps-more-b-averaged"; [ "$(wc -l < "$W/validation/mb-old/attempts.jsonl")" -eq 106 ] && [ ! -e "$L" ] && cp -R "$W/validation/mb-old" "$LEGO_PLANNER/.mb-old-part" && chmod -R u=rwX,go=rX "$LEGO_PLANNER/.mb-old-part" && mv "$LEGO_PLANNER/.mb-old-part" "$L" && say "on the exchange: $L";;
    more-b-unused)  # Only when the 106 and the 90 speak for it: B after 450 steps on the wide grasps, the fair starts and the drifted places, each against 670.
      MB=entity-sft-corrections-4-weaker-pull/training/averaged; export COMMANDS=grasp STARTS=$W/wide-starts.json; play mb-wide $MB; [ -e rollouts_finish ] || play r2-wide entity-sft-corrections-2-same-model/training; $PY -W ignore validate.py compare "$W/validation/mb-wide" "$W/validation/r2-wide" 2>/dev/null
      [ -e rollouts_finish ] || { export COMMANDS="grasp push" STARTS=$W/fair.json; play mb-fair $MB; $PY -W ignore validate.py compare "$W/validation/mb-fair" "$W/validation/r2-fair" 2>/dev/null; }
      [ -e rollouts_finish ] || { export COMMANDS=place STARTS=$W/drift-validation.json; play mb-drift $MB; $PY -W ignore validate.py compare "$W/validation/mb-drift" "$W/validation/r2-drift" 2>/dev/null; }; unset STARTS COMMANDS;;
    many-plans)  # 670 on the 106 with several draws near the piece; PLANS_NEAR and PLANS_AS are read by validate.py.
      : ${PLANS_NEAR:?} ${PLANS_AS:?}; play r2-many entity-sft-corrections-2-same-model/training; $PY -W ignore validate.py compare "$W/validation/r2-many" "$W/validation/r2-old" 2>/dev/null;;
    short-test)  # One short test's average on the 106, against 670 and test B; SHORT is the folder below outputs, AS its short name.
      : ${SHORT:?} ${AS:?}; grep -q image_layers "$LEGO_ROOT/outputs/$SHORT/training/averaged/entity_config.json" && export CODE=/Users/matt/lego-robot-play-images
      play $AS-old $SHORT/training/averaged; for other in r2-old tb-old; do $PY -W ignore validate.py compare "$W/validation/$AS-old" "$W/validation/$other" 2>/dev/null; done
      L="$LEGO_PLANNER/EVALUATION-ONLY-old-test-grasps-$SHORT-averaged"; [ "$(wc -l < "$W/validation/$AS-old/attempts.jsonl")" -eq 106 ] && [ ! -e "$L" ] && cp -R "$W/validation/$AS-old" "$LEGO_PLANNER/.$AS-part" && chmod -R u=rwX,go=rX "$LEGO_PLANNER/.$AS-part" && mv "$LEGO_PLANNER/.$AS-part" "$L" && say "on the exchange: $L";;
    round4-pushes)  # The 29 pushes from rest, for the side of the goal (coordinator, Dec 26, 00:15): round four's average and 670, same starts and noise.
      R4=${ROUND4:?}; export COMMANDS=push STARTS=$W/wide-pushes-from-rest.json; play r4-push $R4; [ -e rollouts_finish ] || play r2-push entity-sft-corrections-2-same-model/training; $PY -W ignore validate.py compare "$W/validation/r4-push" "$W/validation/r2-push" 2>/dev/null; unset STARTS COMMANDS;;
    round4-unused)  # Only when the 106 and the 90 speak for it: the wide grasps, the fair starts and the drifted places, each against 670.
      R4=${ROUND4:?}; export COMMANDS=grasp STARTS=$W/wide-starts.json; play r4-wide $R4; [ -e rollouts_finish ] || play r2-wide entity-sft-corrections-2-same-model/training; $PY -W ignore validate.py compare "$W/validation/r4-wide" "$W/validation/r2-wide" 2>/dev/null
      [ -e rollouts_finish ] || { export COMMANDS="grasp push" STARTS=$W/fair.json; play r4-fair $R4; $PY -W ignore validate.py compare "$W/validation/r4-fair" "$W/validation/r2-fair" 2>/dev/null; }
      [ -e rollouts_finish ] || { export COMMANDS=place STARTS=$W/drift-validation.json; play r4-drift $R4; $PY -W ignore validate.py compare "$W/validation/r4-drift" "$W/validation/r2-drift" 2>/dev/null; }; unset STARTS COMMANDS;;
    old) play old-new $NEW;;
    longer)  # Failed late starts of the 106: the same noise with 1.0 and 1.5 s of each plan carried out, and as before with other noise.
      export FAILED=$W/validation/old-new COUNT=30; ROWS=31 play longer-1.0 $NEW; REPEAT=10 play longer-other-noise $NEW; ROWS=46 play longer-1.5 $NEW; unset FAILED COUNT
      $PY -W ignore -c "
import validate as v
from pathlib import Path
for n in ('longer-other-noise', 'longer-1.0', 'longer-1.5'):
    l = v.lines(Path('validation') / n); print(f'{n:20} {sum(x[\"success\"] for x in l)} of {len(l)} that had failed now succeed')" 2>/dev/null;;
    *) export STARTS=$W/wide-starts.json COMMANDS=$block; play wide-new $NEW; play wide-k $K; unset STARTS COMMANDS
       $PY -W ignore validate.py compare "$W/validation/wide-new" "$W/validation/wide-k";;
  esac
done
say "blocks ended"
