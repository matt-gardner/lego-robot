# After the table and the ordinary revision: stage and check. Starts nothing.
set -u
W=/Users/matt/dockyard-data/host-runtimes/a2941810-211e-4467-a06a-390267873025/work; cd $W; . ./env.sh
until grep -q "written" table.log && grep -q "built anew" ordinary-drop.log; do sleep 2; grep -q Traceback table.log ordinary-drop.log && { echo FAILED; exit 1; }; done
echo "$LEGO_ROOT/data/sft-audited-20261226" > ordinary-store
echo "$(date +%T) staging"; bash stage_big.sh || { echo "STAGING FAILED"; exit 1; }
for n in big-run-from-mask big-run-from-mask-16 big-run-from-670; do echo "-- $n"; $PY -W ignore check_staged.py $n drops/ALL-ordinary.txt drops/ALL-corrections.txt 2>&1 | grep -v objc; done
$PY - <<'E'
import json
X='/Volumes/App Storage/lego-robot-data/outputs/'
def f(n):
    a=json.load(open(X+n+'/prepared.json'))['argv']; d={}; k=None
    for v in a:
        if v.startswith('--'): k=v; d[k]=[]
        elif k: d[k].append(v)
    return d
g,b=f('depth-mask-image'),f('big-run-from-mask')
for k in sorted(g.keys()|b.keys()):
    if g.get(k)!=b.get(k): print('  ',k,'| G',' '.join(g.get(k,['-']))[-70:],'| big',' '.join(b.get(k,['-']))[-70:])
E
$PY -W ignore draw_shares.py all-corrections-1 2>&1 | grep -v objc
echo "$(date +%T) STAGED AND CHECKED"
