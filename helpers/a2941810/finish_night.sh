#!/bin/bash
# The end of the night in one go: when night-1 has ended, the weights are chosen by the panel (coordinator, Dec 30 11:3xZ), play the 106 once, and the RL test starts from them. usage: finish_night.sh SET
# Rule: the last mean, unless its turning is under .35 and its closing isn't at least .03 above that of step 1500: then 1500.
cd "$(dirname "$0")"; . ./env.sh; L="$LEGO_ROOT/outputs/night-1/log.jsonl"; B=$(grep -c "NIGHT RUN OVER" night-1.log)
until [ "$(grep -c "NIGHT RUN OVER" night-1.log)" -gt "$B" ]; do tail -2 night-1.log | grep -q -e "GIVES UP" -e "SECOND TIME" && { say "THE NIGHT ENDED OTHERWISE"; exit 1; }; sleep 2; done
N=$("$PY" - "$L" <<'E'
import json, os, sys
from pathlib import Path
rows = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get('panel_mean') and (Path(sys.argv[1]).parent / f"weights-{r['step']}-mean/model.pt").exists():
        rows[r['step']] = r['panel_mean']
last = max(rows)
a, b = rows[last], rows[1500]
use = 1500 if a['turn_share'] < .35 and a['closes_on_time'] < b['closes_on_time'] + .03 else last
print(f"last {last}: closing {a['closes_on_time']} turning {a['turn_share']} | 1500: closing {b['closes_on_time']} turning {b['turn_share']} | chosen by the panel: {use}", file=sys.stderr)
print(use)
E
) || { say "NO CHOICE"; exit 1; }
say "THE 106 and the RL test with night-1/weights-$N-mean"
bash lessons_test.sh night-1 "$N" sft-eval-27 2>&1 | grep -v jitc > night-106-end.log; grep -e "THE 106" -e "grasp whole" -e "all  " night-106-end.log | cut -c1-220
"$PY" -W ignore stuck.py "night-1-s$N-exact" 2>/dev/null
exec bash rl_test.sh "night-1/weights-$N-mean" "$1"
