#!/bin/bash
# Three real steps of a staged copy, out by OUT-BY (HHMM UTC). usage: trial_steps.sh RUN OUT-BY
cd "$(dirname "$0")"; . ./env.sh; X="$LEGO_ROOT/outputs/$1"; now() { echo $((10#$(date -u +%H%M))); }
gpu_busy && { say "GPU busy"; exit 1; }
rm -rf "$X"; cp -R "$LEGO_ROOT/outputs/turn-4" "$X"; $PY - "$LEGO_ROOT/outputs/turn-4" "$X" <<'E'
import json,sys
from pathlib import Path
a,b=sys.argv[1:]
for f in Path(b).glob('*.json'):
    f.write_text(f.read_text().replace(a+'/',b+'/').replace('"'+a+'"','"'+b+'"'))
h=json.loads((Path(b)/'training/validation_history.json').read_text())  # Its own start was scored in the winner's run, so the trial needn't.
last=[r for r in h if r['step']==14383]; print('scores of the start found:', len(last))
if last: (Path(b)/'training/start_scores.json').write_text(json.dumps(last[-1]))
E
( while [ "$(now)" -lt $((10#$2)) ]; do sleep 1; [ -e "$X/training/windows.jsonl" ] && [ "$(wc -l < "$X/training/windows.jsonl")" -ge 3 ] && break; done; echo "trial over" > "$X/training/STOP"; say "stop asked" ) &
CODE_NAME=code-closing bash run_next.sh run "$1" 2>&1 | tail -30 | cut -c1-400
say "TRIAL DONE"; gpu_busy && say "GPU STILL BUSY"
