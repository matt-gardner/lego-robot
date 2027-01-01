#!/bin/bash
# The continuous loop (Matt, Dec 31): lessons and fresh plays in one process, new answers join while it runs. usage: loop_c.sh NAME WEIGHTS "UNTIL UTC" SERVER ENGINE_SHA256
# Settings as training C (train_c.sh); a shorter running mean, since the mean plays and its failures should not be those the weights have unlearned already.
cd "$(dirname "$0")"; . ./env.sh; . ./rl-options.sh
[ $# -eq 5 ] || { say "five arguments"; exit 1; }; [ "$(jq -r .set wrong-keys.json)" = "$CORRECTIONS" ] || { say "wrong-keys.json is not for $CORRECTIONS"; exit 1; }
[ -d "$E/$4" ] && [ ! -e "$E/$4/STOPPED" ] || { say "no server $4"; exit 1; }
export COURSE_WEIGHTS='{"ordinary": 0.6, "corrections": 1.9, "turn": 0.5, "push": 0.2}' COURSE_PEAK=${PEAK_C:-4e-5} COURSE_LAST=${LAST_C:-2e-5} HOLD_C=${HOLD_C:-.8} MEAN_C=${MEAN_C:-80}
export DISTANCE=1 NEW_PART=30 IMAGE_LAYERS=12 MIX_POOL=mix-live-3 TURNS_SET=turns-live-3 NIGHT_SEED=${SEED_C:-16} GB=34
export LOOP_SERVER=$4 ENGINE_SHA256=$5 RECORDINGS="$LEGO_PLANNER/other-commands/rl-starts-1/data" LOOP_STEPS=${LOOP_STEPS:-40} REFRESH=180 KEEP_STATES=${KEEP_STATES:-1}
export NO_EARLY_ROLL=1  # Dec 31 20:3xZ (Matt: 180 degrees of wrist; coordinator): places too teach no roll before the piece is in view, and nothing teaches a turn of over 90 degrees where the other way round is nearer (no_early_roll.py).
export FRESH_QUICK=${FRESH_QUICK:-2}  # Coordinator, Dec 31: many different cases once or twice each rather than few often (was 5).
export FRESH_LINES=${FRESH_LINES:-12}  # Coordinator, Jan 1 04:20Z: half of the new-answer windows from whole distance sets, all distances of a set in one step with one noise. 0: as before.
export LOOP_TASKS=${LOOP_TASKS:-place=23,far=11,grasp=7,push=4}  # A third of the places far out, on an open table, as on Matt's page (coordinator, Dec 31).
export OPEN_TABLE_PLAY=1  # The plays see an open table, as on Matt's page and in the standard test (round 1 on Dec 31 still showed walls).
export STEADY=${STEADY:-1} STEADY_SLOTS=${STEADY_SLOTS:-24} STEADY_RENDERERS=${STEADY_RENDERERS:-1} SAVE_STEPS=40 ROUND_PLAYS=45  # Dec 31 22:3xZ (Matt): plays beside the lessons, without rounds (loop_steady.py). STEADY=0: rounds as before.
LEGO_ROOT="$LEGO_ROOT" LEGO_PLANNER="$LEGO_PLANNER" "$PY" bar_test_piles.py || { say "the test piles could not be barred"; exit 1; }  # Every third pile Matt plays is a test.
# Jan 1 11:36Z (262ce8a1): LESSON-HEAVY. 48 windows of new answers a step beside the 24 older corrections, which carry the guards (pairs, act now, elsewhere, pushes); their number an hour is the lever, not many looks at few.
export HEAVY=${HEAVY:-0}  # The numbers: last line of rl-options.sh, which is read anew at every beginning.
exec bash loop_run.sh "$1" "$2" "$3"
