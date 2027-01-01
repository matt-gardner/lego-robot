# Stages and starts the seen-box run (coordinator, Dec 26, 21:35Z). Settings and stop lines fixed before its first scoring. usage: run_seen.sh stage | run
# From G; 450 steps, 3e-5 -> 3e-6 within them, average over 100, scored at 150/300/450. Stop lines against the converted start, on the average, only for gross worsening:
# all +1.0 degrees; grasps after the piece is seen +1.0; spread of steady turns 2x. The verdict is the 106, not these.
set -eu
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh; X="$LEGO_ROOT/outputs"; N=seen-box-from-g; O="$X/$N"; C="$CODES/code-seen"
if [ "$1" = stage ]; then
  S="$LEGO_PLANNER/results/in-picture/blind"; mkdir -p blind-real
  cp "$S/frames-ec55dedf56f8.json" blind-real/corrections.json; cp "$S/frames-b2f42160517b.json" blind-real/ordinary.json; cp "$S/frames-b2f42160517b-heldout.json" blind-real/heldout.json; shasum -a 256 blind-real/*.json
  export BLIND=$W/blind-real BLIND_KIND= ERRORS="$(cat seen-errors.json)" STEPS_=450 EVERY_=150 AVERAGE_=100 GRASPS_=1.0 UNSTEADY_=2.0 PULL_MASK=0.3
  export PANELS="steady=$W/panels-seen/steady.pkl far=$W/panels-seen/goal-far.pkl near=$W/panels-seen/goal-near.pkl"
  bash stage_seen.sh $N depth-mask-image all-corrections-1 "$LEGO_ROOT/data/sft-audited-20261226" - | tail -1 > /dev/null
  $PY - "$X" $N <<'E'
import json,sys
def last(n):
    a=json.load(open(f'{sys.argv[1]}/{n}/prepared.json'))['argv']; d={}; k=None
    for v in a:
        if v.startswith('--'): k=v; d[k]=[]
        elif k: d[k].append(v)
    return d
g,s=last('depth-mask-image'),last(sys.argv[2])
for k in sorted(g.keys()|s.keys()):
    if g.get(k)!=s.get(k): print(' ',k,'| G',' '.join(g.get(k,['-']))[-90:],'| new',' '.join(s.get(k,['-']))[-260:])
E
else
  gpu_busy && { echo "another GPU program runs"; exit 1; }
  [ -e THERMAL-STOP ] && { echo "stopped by heat: $(cat THERMAL-STOP)"; exit 1; }
  export PYTHONPATH="$C/src:$C/scripts"; say "begins $N"
  $PY cool.py heat-$N.jsonl $N & H=$!; trap 'kill $H 2>/dev/null' EXIT
  $PY -W ignore guard.py "$O" 50 memory-$N.jsonl & G=$!
  ( cd "$C"; $PY scripts/sync_gpu_dashboard.py --local --launch-command "$O/prepared.json" --output "$O" --job-id $N 2>&1 ) | grep --line-buffered -v -e objc -e validation_member; say "ended"; sleep 6; kill $G 2>/dev/null
fi
