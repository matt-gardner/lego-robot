# The runs of Dec 27, 09:30Z, both from tonight's model (seen-exact-data-of-g), told exactly, settings as in run_exact.sh. usage: run_next.sh stage|run NAME ORDINARY-STORE BLIND-FOLDER
#   combined:  run_next.sh stage look-first-and-clean  "$LEGO_ROOT/data/ordinary-look-first-20261227/sft"  blind-ordinary-look-first-20261227
#   backup:    run_next.sh stage clean-corrections     "$LEGO_ROOT/data/sft-audited-20261226"              blind-of-g
# Corrections of both: round-4-B-without-faulty. Stop lines as before, against tonight's model.
set -eu
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh; X="$LEGO_ROOT/outputs"; N=$2; O="$X/$N"; C="$CODES/${CODE_NAME:-code-seen}"; PARENT=${PARENT:-seen-exact-data-of-g}
if [ "$1" = stage ]; then
  [ -e "$3/CURRENT.json" ] || { echo "no ordinary set $3"; exit 1; }
  export BLIND=$W/$4 BLIND_KIND= ERRORS='{}' STEPS_=450 EVERY_=${SCORE_EVERY:-150} KEEP_=150 AVERAGE_=100 GRASPS_=1.0 UNSTEADY_=2.0 PULL_MASK=0.08 GOAL_MASK=0 MASK_FAR_=1
  for f in ordinary corrections heldout; do [ -e "$BLIND/$f.json" ] || { echo "no list $f"; exit 1; }; done
  export PANELS="steady=$W/panels-seen/steady.pkl far=$W/panels-seen/goal-far.pkl near=$W/panels-seen/goal-near.pkl"
  sed -e 's|^\. \./big-settings\.sh 32;|. ./big-settings.sh 16; export TURNED=0 CLOSING=0.5;|' stage_seen.sh > stage_next.sh; grep -q "big-settings.sh 16; export TURNED=0" stage_next.sh
  bash stage_next.sh $N $PARENT ${5:-round-4-B-without-faulty} "$3" - | tail -3 | cut -c1-200
  $PY - "$X" $PARENT $N <<'E'
import json,os,sys
def last(n):
    p=json.load(open(f'{sys.argv[1]}/{n}/prepared.json')); d={}; k=None
    for v in p['argv']:
        if v.startswith('--'): k=v; d.setdefault(k,[]).append([])
        elif k: d[k][-1].append(v)
    return p,d
(_,g),(p,s)=last(sys.argv[2]),last(sys.argv[3])
print('what differs from the parent run:')
for k in sorted(g.keys()|s.keys()):
    if g.get(k)!=s.get(k): print(' ',k,'| parent',str(g.get(k))[-110:],'| new',str(s.get(k))[-130:])
print('given twice:',[k for k,v in s.items() if len(v)>1],'| missing files:',[x for x in p['argv'] if x.startswith('/') and not os.path.exists(x)],'| python',p['argv'][0][-20:],'| catalog',p['env']['SO101_LDRAW_SOURCE'],os.path.isdir(p['env']['SO101_LDRAW_SOURCE']))
E
else
  gpu_busy && { echo "another GPU program runs"; exit 1; }
  [ -e THERMAL-STOP ] && { echo "stopped by heat: $(cat THERMAL-STOP)"; exit 1; }
  export PYTHONPATH="$C/src:$C/scripts"; say "begins $N"
  $PY cool.py heat-$N.jsonl $N & H=$!; trap 'kill $H 2>/dev/null' EXIT
  $PY -W ignore guard.py "$O" 50 memory-$N.jsonl & G=$!
  ( cd "$C"; $PY scripts/sync_gpu_dashboard.py --local --launch-command "$O/prepared.json" --output "$O" --job-id $N 2>&1 ) | grep --line-buffered -v -e objc -e validation_member; say "ended"; sleep 6; kill $G 2>/dev/null
fi
