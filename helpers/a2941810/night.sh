# The night beside the Gallery, one GPU program at a time: scoring, the 106 with round four's average, the pushes from rest, then fresh attempts with 670. usage: night.sh UNTIL(HHMM)
# Starts only while the file gallery-said-beside is there (its "training again"). Pause: remove it and touch rollouts_off; it goes on where it was once gallery-said-beside is back.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh; UNTIL=$1
O4=entity-sft-corrections-4/training; export ROUND4=$O4/averaged
over() { N=$(date +%H%M); [ "$N" -ge "$UNTIL" ] && [ "$N" -lt 2000 ]; }
ready() { while [ ! -e gallery-said-beside ]; do over && exit 0; sleep 5; done; rm -f rollouts_off rollouts_finish rollouts_over rollouts_go collect_hold; }
attempt() { for try in 1 2 3 4 5; do ready; "$@" && return 0; say "stopped: $*, try $try"; [ -e gallery-said-beside ] && sleep 60; done; say "GIVEN UP: $*"; return 1; }  # Every step keeps what is finished.
score() { $PY -W ignore score4.py scores-4.json "$@" 2>&1 | grep --line-buffered -v -E "objc|Warning|^  "; [ "${PIPESTATUS[0]}" = 0 ]; }
count() { cat "validation/$1/attempts.jsonl" 2>/dev/null | wc -l | tr -d ' '; }
old() { touch rollouts_go; bash validate.sh sft-eval-2 round4; [ "$(count r4-old)" -ge 106 ]; }
pushes() { touch rollouts_go; bash validate.sh sft-eval-2 round4-pushes; [ "$(count r4-push)" -ge 29 ] && [ "$(count r2-push)" -ge 29 ]; }
say "the night begins, until $UNTIL"
attempt score average4=$O4/averaged raw4=$O4 s670=entity-sft-corrections-2-same-model/training
attempt old; attempt pushes
attempt score s1000=entity-sft-corrections-2-last-330/training averageA=entity-sft-corrections-2-average-670-750-1000 average3=entity-sft-corrections-3-image/training/averaged k=original-entity-sft-256-k/training
for N in $(seq 11 20); do
  for try in 1 2 3; do
    over && break 2
    ready; bash collect.sh $N $N $UNTIL
    [ "$(cat rollouts-d$N/attempts.jsonl 2>/dev/null | wc -l)" -ge 80 ] && break
  done
done
say "the night ended"
