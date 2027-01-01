#!/bin/bash
# R3 (Dec 28, 02:00-04:00Z): waits for the play and the correctors; in that gap the 106 on the control's step 150 and the plans for 21f1f7ff; builds with the winner's draw, all corrections of R1 + R2 + R3, at most 4 draws each, turn-error kinds;
# waits for the coordinator's yes to the diff (file R3-OK), trains (scored only at the end, closing check at step 150 and at the end), then the 106 and the 148. usage: after_play3.sh LATEST-HH:MM
set -euo pipefail
cd "$(dirname "$0")"; . ./env.sh; P="$LEGO_PLANNER"; O=other-commands; END=$(date -j -u -f "%Y-%m-%d %H:%M" "2026-12-28 $1" +%s)
until [ -e "$P/$O/dagger-3/attempts/CLOSED" ]; do sleep 3; done; say "attempts closed: $(cat "$P/$O/dagger-3/attempts/CLOSED")"
( set +e; . ./test-servers.sh; while gpu_busy > /dev/null; do sleep 2; done; rm -f rollouts_off rollouts_finish; touch rollouts_go; $PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
  say "=== the 106, steps-only at step 150"
  ( export SLOTS=$TEST_SLOTS WEIGHTS=steps-only/training/kept/014533/averaged CODE="$CODES/code-seen" WORKERS=1 MOST=8 LIMIT=11 TOLD='{}'; nice -n 5 $PY -W ignore validate.py play "$W/validation/steps150-exact" "$E/$EVAL_SERVER" > play-steps150.log 2>&1 )
  for other in clean-exact clean-control dagger2-exact; do $PY -W ignore validate.py compare validation/steps150-exact validation/$other 2>/dev/null; done
  DUMP="$P/results/r1-compare/plans-157.npz" $PY -W ignore closing_check.py play winner=clean-corrections/training/averaged R2-150=dagger-2/training/kept/014533/averaged R2-450=dagger-2/training/averaged steps-150=steps-only/training/kept/014533/averaged > /dev/null 2>&1
  say "GAP DONE" ) > gap3.log 2>&1 & GAP=$!
until [ -e "$P/results/dagger-3/CLOSED" ] && [ -e "$P/$O/dagger-3/places-after-pick/CLOSED" ] && [ -e "$P/$O/dagger-3/pushes-views/CLOSED" ]; do [ $(date +%s) -ge $END ] && { say "NOT WAITING ANY LONGER"; break; }; sleep 3; done
# lists.txt: one line per part: folder below other-commands | use.txt | frames.json or - | kinds.json or -      (below the planner's folder)
"$PY" - lists3.txt parts3 <<'E'
import json,os,sys
from collections import Counter
from pathlib import Path
P,out=Path(os.environ['LEGO_PLANNER']),Path(sys.argv[2]); out.mkdir(exist_ok=True); F,U,S,seen=[],[],[],set()
OUT=('abd1d633','87f562e0')  # Pushes with another piece on the pushed one.
for i,line in enumerate(l for l in Path(sys.argv[1]).read_text().splitlines() if l.strip() and l[0]!='#'):
    folder,use,frames,kinds=(w.strip() for w in line.split('|'))
    done=[(P/use).parent/'CLOSED',P/'other-commands'/folder/'CLOSED']
    if not (P/use).exists() or not any(d.exists() for d in done): print('MISSING or not closed:',folder); continue
    k=json.loads((P/kinds).read_text()) if kinds!='-' else {}
    names=[l.split()[0] for l in (P/use).read_text().splitlines() if l.strip()]
    keep=[n for n in names if 'held up' not in str(k.get(n,'')) and not any(o in n for o in OUT) and n not in seen]; seen|=set(keep)
    if not keep: continue
    own=out/f'use-{i}.txt'; own.write_text('\n'.join(keep)+'\n'); F.append('other-commands/'+folder); U.append(str(own.resolve()))
    if frames!='-': S.append(str(P/frames))
    print(f'{folder:36} {len(names):4} -> {len(keep):4}',dict(Counter(str(k[n]) for n in keep if n in k).most_common(8)))
(out/'F').write_text(' '.join(F)); (out/'U').write_text('|'.join(U)); (out/'S').write_text('|'.join(S)); print('in all',len(seen))
E
export NEAR_KINDS=1 KNOWN=kinds-near-round-dagger-1-2.json DRAWS=4 SCORE_EVERY=450 PROCESSES=4
bash build_swap.sh dagger-3 clean-corrections round-4-B-without-faulty dagger-1-2-3 "$(cat parts3/F)" "$(cat parts3/U)" "$(cat parts3/S)"
"$PY" -W ignore draws_table.py dagger-3 | grep -E "dagger-1-2-3|different"
wait $GAP || true; say "WAITS FOR R3-OK"; until [ -e R3-OK ]; do sleep 2; done
say "TRAINING BEGINS"; export CODE_NAME=code-closing CLOSING=1 DAY=2026-12-28 TRAIN_UNTIL=03:33 TEST_UNTIL=03:55
bash closing_watch.sh dagger-3 14533 > closing-watch-dagger-3.log 2>&1 &
bash slot.sh dagger-3 dagger3
