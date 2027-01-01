# Matt, Dec 27, 01:21Z: no simulated errors for now. Converted G, direction and box exact, G's bundle of corrections (round-4-B, 16 per step in 2 scenes, closing 0.5, none turned), G's mask settings, no goal mask. usage: run_exact.sh stage | run
# Steps, average, start and stop lines are those of the seen-box run. The list printed after staging is every difference from G's own run.
set -eu
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh; X="$LEGO_ROOT/outputs"; N=seen-exact-data-of-g; O="$X/$N"; C="$CODES/code-seen"
if [ "$1" = stage ]; then
  S="$LEGO_PLANNER/results/in-picture/blind"; L="$S/frames-98e934c4d3c0.json"; [ -e "$L" ] || { echo "the blind list for round-4-B is missing: $L"; exit 1; }
  mkdir -p blind-of-g; cp "$L" blind-of-g/corrections.json; cp blind-real/ordinary.json blind-real/heldout.json blind-of-g/
  $PY - "$LEGO_ROOT" <<'E'
import json,sys
from pathlib import Path
s=Path(sys.argv[1])/'data/corrections/round-4-B/sft'; rev=json.loads((s/'CURRENT.json').read_text())['revision']; assert rev.startswith('98e934c4d3c0'), rev
r=json.loads((s/'revisions'/rev/'collection.json').read_text())['recordings']; new,old=(json.loads(Path(f).read_text()) for f in ('blind-of-g/corrections.json','blind-real/corrections.json'))
g=[k for k,v in r.items() if v['command']=='grasp']; missing=[k for k in g if k not in new]; other=[k for k in g if k in old and k in new and any(old[k][f]!=new[k][f] for f in ('blind','seen','closes'))]
print(len(g),'grasps,',len(missing),'missing in the list,',len(other),'differ from the old list,',sum(new[k]['blind'] for k in g if k in new),'blind'); assert not missing and not other
E
  export BLIND=$W/blind-of-g BLIND_KIND= ERRORS='{}' STEPS_=450 EVERY_=150 AVERAGE_=100 GRASPS_=1.0 UNSTEADY_=2.0 PULL_MASK=0.08 GOAL_MASK=0 MASK_FAR_=1
  export PANELS="steady=$W/panels-seen/steady.pkl far=$W/panels-seen/goal-far.pkl near=$W/panels-seen/goal-near.pkl"
  sed -e 's|^\. \./big-settings\.sh 32;|. ./big-settings.sh 16; export TURNED=0 CLOSING=0.5;|' stage_seen.sh > stage_data.sh; grep -q "big-settings.sh 16; export TURNED=0" stage_data.sh
  bash stage_data.sh $N depth-mask-image round-4-B "$LEGO_ROOT/data/sft-audited-20261226" - | tail -1 > /dev/null
  $PY - "$X" depth-mask-image $N <<'E'
import json,sys
def last(n):
    a=json.load(open(f'{sys.argv[1]}/{n}/prepared.json'))['argv']; d={}; k=None
    for v in a:
        if v.startswith('--'): k=v; d[k]=[]
        elif k: d[k].append(v)
    return d
g,s=last(sys.argv[2]),last(sys.argv[3])
for k in sorted(g.keys()|s.keys()):
    if g.get(k)!=s.get(k): print(' ',k,'| seen-box',' '.join(g.get(k,['-']))[-90:],'| new',' '.join(s.get(k,['-']))[-90:])
E
else
  gpu_busy && { echo "another GPU program runs"; exit 1; }
  [ -e THERMAL-STOP ] && { echo "stopped by heat: $(cat THERMAL-STOP)"; exit 1; }
  export PYTHONPATH="$C/src:$C/scripts"; say "begins $N"
  $PY cool.py heat-$N.jsonl $N & H=$!; trap 'kill $H 2>/dev/null' EXIT
  $PY -W ignore guard.py "$O" 50 memory-$N.jsonl & G=$!
  ( cd "$C"; $PY scripts/sync_gpu_dashboard.py --local --launch-command "$O/prepared.json" --output "$O" --job-id $N 2>&1 ) | grep --line-buffered -v -e objc -e validation_member; say "ended"; sleep 6; kill $G 2>/dev/null
fi
