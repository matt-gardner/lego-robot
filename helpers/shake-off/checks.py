"""checks.py KIND OUT.jsonl K N : evaluation only. Appends one row a start with the outcome and a digest of the orders found.
KIND starts: the 64 earlier starts (limit 150 s); place: the 60 pieces, each to be placed (120 s); grasp: the same, to be grasped (120 s); near: the plate from slightly different hands (420 s)."""
import hashlib, json, resource, sys, time
from pathlib import Path
import numpy as np
from so101 import arm_planner as planner, demo_recorder
from so101.play import table as tables
from so101.play.piles import Piles

kind, out, k, n = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
home = Path('/mnt/dockyard/lego-robot-data'); piles = Piles(home / 'data', home / 'play/prepared/index.json')
demo_recorder.engine(demo_recorder.REALTIME_ENGINE, home / 'data/engine')
table = tables.Table(tables.on_wide_table(planner.Arm(str(piles.robot))))
work = Path('/mnt/data/lego-planner-takeover/work/grasp-search')
real = tables.command_continuation.goings
notes = []
def shown(*a, **b):
    for report, going in real(*a, **b):
        rec = getattr(going, 'recorder', None)
        notes.append([report['kind'], bool(report['success']), report.get('why'), getattr(going, 'shaken', ''), bool(getattr(going, 'known', None) is not None and report['kind'] and not np.allclose(getattr(going, 'aim', going.trial.goal) if going.trial.goal is not None else 0, going.trial.goal if going.trial.goal is not None else 0))])
        if report['success']: notes[-1].append(round(report.get('carried_along_mm', 0)))
        yield report, going
tables.command_continuation.goings = shown

def ask(name, load, command, target, goal, limit, q=None, bodies=None):
    table.load(load)
    print('loaded, peak', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, flush=True)
    if bodies is not None:
        table.q, table.jaw_set = np.array(q, float), True
        table._fresh(np.array(bodies, float))
    notes.clear(); began = time.monotonic()
    try:
        table.begin(command, target, goal)
        told = dict(done=False)
        while not told['done']: told = table.plan(lambda: time.monotonic() - began > limit)
        digest = hashlib.sha1(table.orders.tobytes()).hexdigest()[:12] if told['found'] else None
    except (tables.Refused, demo_recorder.Failed) as error:
        told, digest = dict(found=False, why=f'refused: {error}', tried=0), None
    seconds = time.monotonic() - began; table.running = False
    row = dict(name=name, command=command, found=told['found'], tried=told['tried'], why=told['why'], s=round(seconds, 1), out_of_time=seconds > limit, digest=digest, peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), notes=list(notes))
    with open(out, 'a') as f: f.write(json.dumps(row) + '\n')
    print(name, command, row['found'], row['tried'], row['s'], row['peak_gb'], flush=True)

done = {json.loads(line)['name'] for line in out.read_text().splitlines()} if out.exists() else set()
def load(pile, poses=None):
    r = piles.record(pile)
    return dict(parts=[r['raw'][p] for p in r['parts']], poses=r['poses'] if poses is None else poses, walls=[])

if kind == 'starts':
    names = {x.name[-4:]: x for x in sorted((home / 'play/plays').iterdir(), reverse=True)}
    for tail in (work / 'starts.txt').read_text().split()[k::n]:
        if tail in done: continue
        d = json.load(open(names[tail] / 'play.json')); m = np.load(names[tail] / 'motion.npz'); e = d['ended']
        q, bodies = m['joint_positions_rad'][d['first']], m['body_poses_xyz_wxyz'][d['first']].astype(float)
        ask(tail, load(d['pile'], bodies), e['command'], e['target'], e['goal'], 150, q, bodies)
elif kind == 'near':
    state = json.load(open(work / 'matt-plate-start-182646.json'))['state']
    rng = np.random.default_rng(5)
    for i in range(8):
        where = 'matt' if i % 2 == 0 else 'home'
        q = np.array(state['joints'] if where == 'matt' else table.home, float); q[:5] += rng.uniform(-.02, .02, 5) * (i > 1)
        if (i not in map(int, sys.argv[5:]) if len(sys.argv) > 5 else i % n != k) or f'{where}{i // 2}' in done: continue
        ask(f'{where}{i // 2}', load('pile_1283', state['bodies']), 'place', 69, state['goal'], 420, q, state['bodies'])
else:
    rows = [json.loads(line) for part in (0, 1) for line in open(f'/workspace/lego-robot/helpers/cde2c47a/before-{part}.jsonl')]
    for row in rows[k::n]:
        name = f"{row['pile']} {row['target']}"
        if name in done: continue
        goal = None
        if kind == 'place':
            table.load(load(row['pile'])); spot = np.random.default_rng(int(row['pile'][5:]) * 1000 + row['target'])
            points = np.vstack([planner.surface_points(part) @ planner.rotation(pose[3:]).T + pose[:3] for part, pose in zip(table.parts, table.demo.world.poses())])
            best = max(((r * np.cos(a), r * np.sin(a)) for r, a in zip(spot.uniform(.18, .28, 200), spot.uniform(-1.2, 1.2, 200))), key=lambda g: np.linalg.norm(points[:, :2] - g, axis=1).min())
            goal = [float(v) for v in best]
        ask(name, load(row['pile']), kind, row['target'], goal, 120)
