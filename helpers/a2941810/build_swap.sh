#!/bin/bash
# Builds, checks and stages one round as the winner was trained: its set, its draw, its roll lists; only the corrections of own attempts are swapped in, kind for kind. Starts nothing.
# usage: build_swap.sh RUN PARENT-RUN BASE-SET NEW-NAME "FOLDER ..." "USE.txt|USE.txt ..." "FRAMES.json|..."      paths may hold spaces, so | parts them; FOLDERs lie below the planner's folder
set -euo pipefail
cd "$(dirname "$0")"; . ./env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
RUN=$1; PARENT=$2; BASE=$3; NEW=$4; read -ra FOLDERS <<< "$5"; N="round-$NEW"; D="$LEGO_ROOT/data/corrections"; STEPS=450
USE=(); while IFS= read -r f; do [ -n "$f" ] && USE+=("$f"); done <<< "${6//|/$'\n'}"; SEEN=(); while IFS= read -r f; do [ -n "$f" ] && SEEN+=("$f"); done <<< "${7//|/$'\n'}"
say "set $N from $BASE"
[ -e "$D/$N/sft/CURRENT.json" ] || "$PY" -W ignore extend_set5.py "$N" "$BASE" "${FOLDERS[@]}" --only "${USE[@]}" --name "$NEW"
[ -e "blind-$N/heldout.json" ] || "$PY" -W ignore merge_seen_winner.py "$N" "${SEEN[@]}"
say "table"; ls "$D/$N"/sft/indexes/*-v1.json > /dev/null 2>&1 || "$PY" -W ignore extend_table.py "$N" "$BASE"
[ -e "kinds-$N.json" ] || KNOWN=${KNOWN:-kinds-round-dagger-1.json} "$PY" -W ignore kinds_table.py "$N" "blind-$N" "kinds-$N.json"
INSTEAD=$("$PY" - "$D/$N/sft" "$NEW" $STEPS "$PWD/kinds-$N.json" ${DRAWS:-10} <<'E'
import json,sys
from pathlib import Path
s=Path(sys.argv[1]); r=json.loads((s/'revisions'/json.loads((s/'CURRENT.json').read_text())['revision']/'collection.json').read_text())
draws=int(sys.argv[5]); n=sum(e.get('newest')==sys.argv[2] for e in r['corrections'].values()); count=min(6,draws*n//int(sys.argv[3]))  # Rounded down, so that the last steps still have new ones.
print(n,'corrections: up to',count,'swapped per step, none drawn more than',draws,'times',file=sys.stderr); assert n and count
print(json.dumps(dict(swap=dict(sets=[sys.argv[2]],count=count,limit=draws,at_decision=.4,kinds=sys.argv[4],skip=[int(sys.argv[3]),16]))))
E
)
export INSTEAD CODE_NAME=code-closing PARENT; say "staging"
bash run_next.sh stage "$RUN" "$LEGO_ROOT/data/sft-audited-20261226" "blind-$N" "$N" | cut -c1-420
"$PY" -W ignore swap_check.py "$RUN" $STEPS
say "STAGED $RUN"
