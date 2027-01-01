#!/bin/bash
# After "GRPO OVER": cycle 5 a second time with the seeds of grpo-measure-2, then why it gained or not (262ce8a1, Jan 1 20:1xZ): grpo_why.py on four weights, then ten mixed starts of cycles 1-3 x 8 with the start and the end weights. One thing at a time.
# usage: after_grpo.sh SERVER ENGINE-SHA256      ends with the file after-grpo-stop or THERMAL-STOP; what is done is not done again
cd "$(dirname "$0")"; unset DRY; . ./env.sh; export NAME=grpo-1 SERVER=$1 ENGINE_SHA256=$2 WEIGHTS=loop-1-fork-390/weights-1300-mean; P="$LEGO_PLANNER/other-commands"; . ./grpo-options.sh
held() { [ -e after-grpo-stop ] || [ -e THERMAL-STOP ]; }
until tail -3 grpo-run.log | grep -q "GRPO OVER"; do held && { echo "held"; exit 1; }; tail -2 grpo-run.log | grep -qE "GIVES UP|HELD after|FAILED|heat$" && { echo "the trial did not end as planned"; exit 1; }; sleep 10; done
play() {  # FOLDER WEIGHTS, as measure() in grpo.sh
  [ -e "$P/$1/attempts/CLOSED" ] && return 0; held && { echo "held before $1"; exit 1; }
  ( unset SEED STARTS NAME AHEAD KEEP EACH WEIGHTS HEAD NOISE LISTED KEEP_STATES; export RECORDINGS="$P/rl-starts-1/data"; rm -f rollouts_over rollouts_finish; $PY -W ignore add_starts.py "$SERVER" "$P/$1/STARTS.json" training > "add-$1.log" 2>&1
    SLOTS=32 WORKERS=4 MOST=16 LIMIT=34 bash play_round.sh "$1" "$SERVER" "$2" 40 ) >> after-grpo-plays.log 2>&1
  [ -e "$P/$1/attempts/CLOSED" ] || { echo "$1 FAILED"; exit 1; }; echo "$(date -u +%H:%M:%S) $1 played"; }
mkdir -p "$P/grpo-measure-5b"; [ -e "$P/grpo-measure-5b/STARTS.json" ] || cp "$P/grpo-measure-2/STARTS.json" "$P/grpo-measure-5b/STARTS.json"
play grpo-measure-5b grpo-1/weights-5
$PY grpo_measure.py grpo-measure-1 grpo-measure-2 grpo-measure-3 grpo-measure-5 grpo-measure-5b; $PY grpo_measure.py grpo-measure-2 grpo-measure-5b
for w in "$WEIGHTS" grpo-1/weights-3 grpo-1/weights-4 grpo-1/weights-5; do held && { echo "held before $w"; exit 1; }
  [ -s "grpo-why-${w//\//-}.json" ] || PYTHONPATH="$CODES/code-closing/src:$CODES/code-closing/scripts:." $PY -W ignore grpo_why.py ask "$w" 2>&1 | grep -E "ASKED|Error"; done
play grpo-why-start "$WEIGHTS"
play grpo-why-end grpo-1/weights-5
echo "$(date -u +%H:%M:%S) AFTER GRPO OVER"
