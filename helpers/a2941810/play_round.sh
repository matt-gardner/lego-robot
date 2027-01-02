#!/bin/bash
# A round of the model's own attempts on TRAINING piles, corrected by the planner while it runs. Never a score.
# usage: play_round.sh FOLDER "SERVER [SERVER ...]" WEIGHTS-BELOW-OUTPUTS [MINUTES=35]      e.g. play_round.sh dagger-1 "sft-heaps-2 sft-heaps-4" clean-corrections/training/averaged
# The start list is $LEGO_PLANNER/other-commands/FOLDER/STARTS.json; what is ready plays, in its order, each start on the server that has it; the servers share 24 slots. After MINUTES no attempt begins any more, the running ones end; 6 minutes later everything is off.
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh; umask 022
R=$1; D="$LEGO_PLANNER/other-commands/$R"; O="$D/attempts"; MINUTES=${4:-35}; SERVERS=(); KNOWN=()
[ -e THERMAL-STOP ] && { say "stopped by heat"; exit 1; }; gpu_busy && { say "GPU busy"; exit 1; }
for S in $2; do [ -d "$E/$S" ] && [ ! -e "$E/$S/STOPPED" ] || { say "no server $S"; exit 1; }; pgrep -f "add_starts.py $S " > /dev/null && { say "starts are still prepared on $S: stop that first"; exit 1; }; SERVERS+=("$E/$S"); KNOWN+=("servers/$S/starts.json"); done
[ -e "$O/CLOSED" ] && { say "$R is closed already"; exit 1; }
[ -e "$LEGO_ROOT/outputs/$3/model.pt" ] || { say "no weights $3"; exit 1; }
rm -f rollouts_off rollouts_finish; touch rollouts_go; mkdir -p "$O"; for S in $2; do $PY -W ignore add_starts.py "$S" "$D/STARTS.json" training 00:01 | tail -1 | cut -c1-120; done  # What is not prepared is withdrawn, so that nothing is prepared beside the play.
$PY cool.py heat-play.jsonl & H=$!; trap 'kill $H 2>/dev/null' EXIT
$PY - "$D/STARTS.json" "${KNOWN[@]}" > "ready-$R.json" <<'E' || exit 1
import json,sys
from collections import Counter
known={}
for f in sys.argv[2:]: known.update({k:v for k,v in json.load(open(f)).items() if v=='ready'})
rows=[s for s in json.load(open(sys.argv[1])) if known.get(s['name'])=='ready']; print(json.dumps(rows)); print(len(rows),'starts are ready',dict(Counter(s['command'] for s in rows)),file=sys.stderr); sys.exit(not rows)
E
export COLLECT=1 WEIGHTS=$3 STARTS="$W/ready-$R.json" CODE="${CODE:-$CODES/code-closing}" SLOTS=${SLOTS:-20} WORKERS=${WORKERS:-1} MOST=${MOST:-8} LIMIT=${LIMIT:-11} TOLD='{}'
say "PLAY $R with $3, $MINUTES min"; nice -n 5 $PY -W ignore validate.py play "$O" "${SERVERS[@]}" > "play-$R.log" 2>&1 & V=$!
BEGAN=$(date +%s); while kill -0 $V 2>/dev/null; do T=$(( $(date +%s) - BEGAN ))
  [ $T -ge $((MINUTES * 60)) ] && [ ! -e rollouts_finish ] && { say "no new attempts, the running ones end"; touch rollouts_finish; }
  [ $T -ge $((MINUTES * 60 + 360)) ] && { say "OUT OF TIME"; kill $V; sleep 5; }; sleep 2; done
grep -E "attempts,|error:|Error|refused|ready" "play-$R.log" | tail -4 | cut -c1-300
$PY - "$O" <<'E' || { say "NOT CLOSED: $R"; rm -f rollouts_finish; exit 1; }
import json,sys
from collections import Counter
from pathlib import Path
o=Path(sys.argv[1]); r=[json.loads(l) for l in (o/'attempts.jsonl').read_text().splitlines()]
assert r and len({x['attempt'] for x in r})==len(r) and all((o/d/(x['attempt']+'.npz')).exists() for x in r for d in ('motion','decisions')), 'files missing'
print(len(r),'attempts (training piles, no score); succeeded',{f'{c}, {k}':f"{sum(x['success'] for x in r if (x['command'],x['test_kind'])==(c,k))} of {n}" for (c,k),n in sorted(Counter((x['command'],x['test_kind']) for x in r).items())})
(o/'CLOSED').write_text(f'{len(r)} attempts\n')
E
rm -f rollouts_finish; say "PLAY $R CLOSED"; gpu_busy; date -u
