# Stages the big run anew in its three forms, with the newest revision of the correction set. usage: stage_big.sh      Starts nothing; no trainer may run.
set -eu
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; export LEGO_ROOT="/Volumes/App Storage/lego-robot-data"; . ./env.sh; X="$LEGO_ROOT/outputs"
[ -e ordinary-store ] && export ORDINARY="$(cat ordinary-store)"  # An ordinary view of its own, without dropped recordings.
one() { # NAME PARENT START-SCORES 32|16
  [ -e "$X/$1/training/sft_training.json" ] && { echo "$1 has begun already"; exit 1; }
  [ -e "$X/$1" ] && rm -r "$X/$1"
  . ./big-settings.sh $4; FROM=$2 NAME=$1 bash launch7.sh stage all-corrections-1; cp "$3" "$X/$1/training/start_scores.json"; }
one big-run-from-mask depth-mask-image "$X/depth-mask-image/end_scores.json" 32
one big-run-from-mask-16 depth-mask-image "$X/depth-mask-image/end_scores.json" 16
one big-run-from-670 entity-sft-corrections-2-same-model "$X/depth-mask-image/training/start_scores.json" 16
$PY - <<'E'
import json
f = lambda n: json.load(open('/Volumes/App Storage/lego-robot-data/outputs/' + n + '/prepared.json'))['argv']
a = f('big-run-from-mask')
print([(v, a[i + 1]) for i, v in enumerate(a) if v.startswith(('--mask', '--depth-', '--image', '--corrections', '--learning-rate-fall', '--average', '--stop', '--micro', '--mps', '--renderer', '--validation-from', '--keep'))][-26:])
E
cat "$LEGO_ROOT/data/corrections/all-corrections-1/sft/CURRENT.json"; echo; date
