#!/bin/bash
# The turned scenes the fast trainer hasn't got yet, as a set to render from. usage: build_more_turns.sh SET LIST.json[:CUT-OFF.json] ... -- FOLDER ...     lists below results/turn-data, folders below the planner's folder. CPU, no pictures.
set -euo pipefail; cd "$(dirname "$0")"; . ./env.sh; export OMP_NUM_THREADS=1
SET=$1; shift; LISTS=(); while [ "$1" != "--" ]; do LISTS+=("$1"); shift; done; shift
"$PY" - "$SET" "${LISTS[@]}" <<'E'
import json,os,sys
from collections import Counter
from pathlib import Path
T=Path(os.environ['LEGO_PLANNER'])/'results/turn-data'; stays={}; seen=Counter()
for word in sys.argv[2:]:
    name,_,cut=word.partition(':'); data=json.loads((T/name).read_text()); drop=set(json.loads((T/cut).read_text())['drop']) if cut else set()
    for s in data['scenes']:
        rows=[r for r in s['recordings'] if r['id'] not in drop]
        if len(rows)<2: seen['too few left']+=1; continue
        seen[name]+=1; seen['stay' if any(r['stay'] for r in rows) else 'only turns']+=1; seen[rows[0].get('turned','piece')]+=1
        for r in rows: stays[f"{s['pile']}/{Path(r['folder']).name}"]=bool(r['stay'])
Path(f'stays-{sys.argv[1]}.json').write_text(json.dumps(stays)); Path(f'use-{sys.argv[1]}.txt').write_text(''.join(k+'\n' for k in stays)); print(len(stays),'answers',dict(seen))
E
STAYS="stays-$SET.json" nice -n 19 "$PY" -W ignore extend_set7.py "$SET" round-dagger-1-2-3 "$@" --only "use-$SET.txt" --name turn-scenes
