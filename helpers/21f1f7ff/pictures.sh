# Sheets of new answers. usage: pictures.sh NAME ROUND... : four answers of one new distance set and eight answers to plays of these rounds
cd /tmp/planner; N=$1; shift; python3 - "$@" <<'Q' > /tmp/planner/$N.folders
import json,random,sys,collections
E='/mnt/data/lego-planner-takeover/'; A=[json.loads(l) for l in open(E+'loop/answered.jsonl')]; random.seed(len(A))
g={r.get('line') for r in A}
L=[r for r in map(json.loads,open(E+'work/sight-sets/first-sets.jsonl')) if r['line'] not in g and r['line']!='pile_0516-423-p116']
if L:
    n=random.choice(sorted({r['line'] for r in L}))
    for r in sorted((r for r in L if r['line']==n),key=lambda r:r['camera_mm'])[:4]: print(r['folder'])
by=collections.defaultdict(list)
for r in A:
    if r['source']=='play' and str(r['from_attempt'])[:5] in sys.argv[1:]: by[r['kind']].append(r)
out=[]
while len(out)<8 and any(by.values()):
    for k in list(by):
        if by[k] and len(out)<8: out.append(by[k].pop(random.randrange(len(by[k]))))
for r in out: print(E+'loop/answered/trajectories/'+r['trajectory']); print(r['trajectory'],r['kind'],file=sys.stderr)
Q
cd loop-run; E=/mnt/data/lego-planner-takeover; PYTHONWARNINGS=ignore PYTHONPATH=src:scripts:experiments/planner_takeover:/tmp/planner OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SO101_ROBOT_ASSETS=$E/data/robot/assets SEEN_PIXELS=640 MUJOCO_GL=egl nice -n 15 /home/claude/venv-planner/bin/python experiments/planner_takeover/sheets_of.py $E/data /tmp/planner/$N $(cat /tmp/planner/$N.folders) 2>&1 | grep -v "LEGOPHYS\|^$"
