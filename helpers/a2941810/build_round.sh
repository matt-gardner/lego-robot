#!/bin/bash
# Builds, checks and stages one round: the base's corrections plus the newest ones, drawn in fixed portions. Starts nothing. Stops at the first error.
# usage: build_round.sh RUN PARENT-RUN BASE-SET NEW-SET-NAME "FOLDER ..." "USE.txt ..." "FRAMES.json ..." SECOND [OF]
#   FOLDER: below the planner's folder, with trajectories/; USE: accepted pile/trajectory per line; FRAMES: first sight of the new grasps, by recording id
#   SECOND: JSON list of the sets that share 3 windows per step ([] for none); OF: JSON list of newest sets whose grasps give way after the older ones
# The newest get 6 of 16 windows, but at most so many that a correction comes up 10 times on average (coordinator, Dec 27). At least 3 pushes and views stay (LEAST).
# With a reserved group of endings per step: RESERVED=round-3-addition-place-endings LEAST=2, base dagger-base-endings.
set -euo pipefail
cd "$(dirname "$0")"; . ./env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
RUN=$1; PARENT=$2; BASE=$3; NEW=$4; read -ra FOLDERS <<< "$5"; USE=(); while IFS= read -r f; do [ -n "$f" ] && USE+=("$f"); done <<< "${6//|/$'\n'}"; SEEN=(); while IFS= read -r f; do [ -n "$f" ] && SEEN+=("$f"); done <<< "${7//|/$'\n'}"
SECOND=$8; OF=${9:-'["grasp-attempts-tonight"]'}; N="round-$NEW"; D="$LEGO_ROOT/data/corrections"; STEPS=450
say "set $N from $BASE"
[ -e "$D/$N/sft/CURRENT.json" ] || "$PY" -W ignore extend_set5.py "$N" "$BASE" "${FOLDERS[@]}" --only "${USE[@]}" --name "$NEW"
[ -e "blind-$N/heldout.json" ] || BEFORE="blind-$BASE/corrections.json" "$PY" merge_seen.py "$N" ${SEEN[@]+"${SEEN[@]}"}
say "table"; ls "$D/$N"/sft/indexes/*-v1.json > /dev/null 2>&1 || "$PY" -W ignore extend_table.py "$N" "$BASE"
INSTEAD=$("$PY" - "$D/$N/sft" "$NEW" "$SECOND" "$OF" $STEPS "$PWD/blind-$N/corrections.json" ${HOME_WINDOWS:-1} ${LEAST:-3} <<'E'
import json,sys
from pathlib import Path
s=Path(sys.argv[1]); r=json.loads((s/'revisions'/json.loads((s/'CURRENT.json').read_text())['revision']/'collection.json').read_text())
n=sum(e.get('newest')==sys.argv[2] for e in r['corrections'].values()); second=json.loads(sys.argv[3]); count=min(6,10*n//int(sys.argv[5]))
print(n,'corrections in the newest round:',count,'windows per step,',round(count*int(sys.argv[5])/max(n,1),1),'draws each',file=sys.stderr)
assert count, 'too few corrections for a round'
print(json.dumps(dict(portions=[dict(sets=[sys.argv[2]],count=count,at_decision=.4)]+([dict(sets=second,count=3)] if second else []),of=json.loads(sys.argv[4]),least_other=int(sys.argv[8]),home=dict(file=sys.argv[6],frames=75,count=int(sys.argv[7])))))
E
)
export INSTEAD CODE_NAME=code-closing PARENT; say "staging"
bash run_next.sh stage "$RUN" "$LEGO_ROOT/data/sft-audited-20261226" "blind-$N" "$N" | cut -c1-420
"$PY" step_table.py "$RUN" $STEPS
say "STAGED $RUN"
