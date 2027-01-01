# Judging the depth-mask-image run beside the Gallery, one GPU program at a time. usage: judge_g.sh UNTIL(HHMM)
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh
quiet() { grep --line-buffered -v -E "objc|arning|WARN|Reducing|Loading|jitc"; }
[ -e panels/rest.pkl ] || SIGHT_SET=rest nice $PY -W ignore sight.py render 2>&1 | quiet
$PY -W ignore mask_score.py mps depth-mask-image/training/averaged "$LEGO_PLANNER/review/mask-learned-20261226.png" 2>&1 | quiet; say "MASK SCORE"
bash after_tests.sh $1 G=depth-mask-image
G=depth-mask-image/training/averaged; S=entity-sft-corrections-2-same-model/training; B=test-150-B-weaker-pull/training/averaged
for set in rest sight; do for one in 670=$S G=$G B=$B; do
  for try in 1 2 3; do [ -e rollouts_off ] && break 3; [ "$(date +%H%M)" -ge "$1" ] && break 3; SIGHT_SET=$set $PY -W ignore sight.py score "$LEGO_PLANNER/results/plans/$set" $one 2>&1 | quiet; [ "${PIPESTATUS[0]}" = 0 ] && break; done
done; chmod -R u=rwX,go=rX "$LEGO_PLANNER/results/plans"; say "PLANS OF $set"; done
say "G IS JUDGED"
