# The model's own whole grasps on TRAINING piles in heaps, for the planner to correct. Never a score. Until 12:12Z, as many in list order as fit. usage: heaps.sh WEIGHTS-BELOW-OUTPUTS
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh; D="$LEGO_PLANNER/other-commands/${2:-own-attempts-heaps-20261227}"; O="$D/attempts"
END=$(date -j -u -f "%Y-%m-%d %H:%M" "${UNTIL:-2026-12-27 23:55}" +%s)
[ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }; gpu_busy && { say "GPU busy"; exit 1; }
rm -f rollouts_off rollouts_finish; touch rollouts_go; $PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
$PY - "$D/STARTS.json" servers/sft-heaps-2/starts.json > heaps-ready.json <<'E' || exit 1
import json,sys
known=json.load(open(sys.argv[2])); rows=[s for s in json.load(open(sys.argv[1])) if known.get(s['name'])=='ready']; print(json.dumps(rows)); print(len(rows),'starts are ready',file=sys.stderr); sys.exit(not rows)
E
export COLLECT=1 WEIGHTS=$1 STARTS="$W/heaps-ready.json" CODE="$CODES/code-seen" SLOTS=24 WORKERS=1 MOST=8 LIMIT=11 TOLD='{}'
say "own attempts of $1"; nice -n 5 $PY -W ignore validate.py play "$O" "$E/sft-heaps-2" > heaps.log 2>&1 & V=$!
while kill -0 $V 2>/dev/null; do
  [ $(date +%s) -ge $((END - 100)) ] && touch rollouts_finish  # No new ones; the running ones end.
  [ $(date +%s) -ge $END ] && { say "OUT OF TIME"; kill $V; sleep 5; }; sleep 2; done
grep -E "attempts,|error:|Error|refused|ready" heaps.log | tail -4; wc -l "$O/attempts.jsonl"; chmod -R a+rX "$D"
$PY - "$O/attempts.jsonl" "$D/STARTS.json" <<'E'
import json,os,sys
from pathlib import Path
f=Path(sys.argv[1]); starts={s['name']:s for s in json.loads(Path(sys.argv[2]).read_text())}
r=[json.loads(l) for l in open(f)]; r=[{**{k:v for k,v in starts[x['start']].items() if k not in ('name','number','seed')},'for_score':False,**x} for x in r]  # As in attempts-21: what the start is, beside what happened.
assert len({x['attempt'] for x in r})==len(r) and all((f.parent/d/(x['attempt']+'.npz')).exists() for x in r for d in ('motion','decisions')), 'files missing'
t=f.with_suffix('.part'); t.write_text(''.join(json.dumps(x)+'\n' for x in r)); os.replace(t,f)
(f.parent/'starts.json').write_text(json.dumps([starts[x['start']] for x in r])); (f.parent/'CLOSED').write_text(f'{len(r)} attempts\n')
print(len(r),'attempts,',sum(x['success'] for x in r),'succeeded (training piles, no score); with touches:',sum('touches' in x['outcome'] for x in r),'| complete, closed')
E
chmod -R a+rX "$D"
rm -f rollouts_finish; say "HEAPS OFF"; gpu_busy; date -u
