#!/bin/bash
# R4, variant "teach the turn": R3 as it was (winner's draw, 491 corrections swapped in, rates 1e-5 -> 1e-6) and one thing more: every step also gets SCENES whole scenes that differ only in how the piece lies, up to LIES lies each, always one where the hand is right already.
# usage: build_turn.sh RUN SCENES.json [SCENES=4] [LIES=3]      SCENES.json: r4-scenes.json of 21f1f7ff, or 'mirror' for the list of 26 December (a trial). Starts nothing.
set -euo pipefail
cd "$(dirname "$0")"; . ./env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
RUN=$1; LIST=$2; S=${3:-4}; L=${4:-3}; BASE=round-dagger-1-2-3; N=round-turn-$RUN; D="$LEGO_ROOT/data/corrections"
"$PY" - "$LIST" "stays-$RUN.json" "use-$RUN.txt" <<'E'
import json,os,sys
from collections import Counter,defaultdict
from pathlib import Path
P=Path(os.environ['LEGO_PLANNER'])
if sys.argv[1]=='mirror': rows=[r for r in json.loads((P/'results/turn-data/mirror-scenes.json').read_text()) if not r['leave_out']]
else:
    d=json.loads(Path(sys.argv[1]).read_text()); d=d.get('scenes',d) if isinstance(d,dict) else d
    rows=[dict(r,id=Path(r['folder']).name if r.get('folder') else r['id'],set=s['set'],pile=s['pile'],scene=s.get('scene') or s.get('id'),stay=r['stay'] if isinstance(r.get('stay'),bool) else (r.get('answer') or r.get('stay'))=='stay') for s in (d.values() if isinstance(d,dict) else d) for r in s['recordings']]
by=defaultdict(list)
for r in rows: by[r['set'],r['scene']].append(r)
ok=[r for own in by.values() if {x['stay'] for x in own}=={True,False} for r in own]
Path(sys.argv[2]).write_text(json.dumps({f"{r['pile']}/{r['id']}":bool(r['stay']) for r in ok})); Path(sys.argv[3]).write_text(''.join(f"{r['pile']}/{r['id']}\n" for r in ok))
print(len(ok),'lies,',sum(r['stay'] for r in ok),'to stay at, on',len({r['pile'] for r in ok}),'piles; scenes',dict(Counter(k[0] for k,own in by.items() if {x['stay'] for x in own}=={True,False})))
E
say "set $N"
[ -e "$D/$N/sft/CURRENT.json" ] || STAYS="stays-$RUN.json" "$PY" -W ignore extend_set7.py "$N" "$BASE" corrections/grasp-mirror-near-20261226 corrections/grasp-mirror-far-20261226 corrections/grasp-turned-near-20261226 corrections/grasp-turned-wide-stay-20261226 ${MORE_SETS:-} --only "use-$RUN.txt" --name turn-scenes
ls "$D/$N"/sft/indexes/*-v1.json > /dev/null 2>&1 || "$PY" -W ignore extend_table.py "$N" "$BASE"
export INSTEAD=$("$PY" -c "
import json; i=json.loads('''$("$PY" -c "
import json,os
a=json.load(open(os.environ['LEGO_ROOT']+'/outputs/dagger-3/prepared.json'))['argv']; print(a[len(a)-a[::-1].index('--corrections-instead')])")'''); i['scenes']=dict(sets=['turn-scenes'],count=$S,lies=$L,noisy=${NOISY:-0.75},roll=${ROLL_TIMES:-5}); print(json.dumps(i))")
MORE=$((S * L)); export PER_=$((16 + MORE)) PULL_=$("$PY" -c "print((16+$MORE)/32)") RATES="${RATES:-1e-5 1e-6}" IMAGE_RATE_=${IMAGE_RATE_:-3.3e-6} SCORE_EVERY=450 CODE_NAME=code-closing PARENT=clean-corrections  # Every window counts the same, as before: 1/32.
say "staging: $PER_ windows of corrections a step, weight $PULL_"
bash run_next.sh stage "$RUN" "$LEGO_ROOT/data/sft-audited-20261226" blind-round-dagger-1-2-3 "$N" | cut -c1-420
"$PY" -W ignore turn_check.py "$RUN" dagger-3 450
say "STAGED $RUN"
