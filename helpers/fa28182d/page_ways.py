"""page.py OUT SRC JOBS.json FROM STEP: every way the page's planner of the tree SRC tries from given starts, with a checksum of its orders."""
import hashlib, json, os, sys, time
out, src = sys.argv[1], sys.argv[2]
sys.path[:0] = [src + '/src', src + '/scripts']
from pathlib import Path
import numpy as np
import so101
assert list(so101.__path__)[0].startswith(src + '/')
from so101 import arm_planner as planner, demo_recorder
from so101.play import table as tables
from so101.play.piles import Piles
H = Path('/mnt/dockyard/lego-robot-data')
jobs = json.loads(Path(sys.argv[3]).read_text())[int(sys.argv[4])::int(sys.argv[5])]
piles = Piles(H / 'data', H / 'play/prepared/index.json')
demo_recorder.engine(demo_recorder.REALTIME_ENGINE, H / 'data/engine')
had = {json.loads(l)['name'] for l in open(out)} if os.path.exists(out) else set()
f = open(out, 'a')
for j in jobs:
    if j['name'] in had:
        continue
    table = tables.Table(tables.on_wide_table(planner.Arm(str(piles.robot))))
    record = piles.record(j['pile'])
    poses = np.load(j['bodies'][0])['body_poses_xyz_wxyz'][j['bodies'][1]] if j.get('bodies') else record['poses']
    try:
        table.load(dict(parts=[record['raw'][c] for c in record['parts']], poses=poses, walls=[]))
        if j.get('joints'):
            table.q = np.array(j['joints'], float)
            table._fresh(poses)
        if j.get('base'):
            table.stand(j['base'])
        table.begin(j['command'], j['target'], j['goal'])
    except Exception as e:
        f.write(json.dumps(dict(name=j['name'], refused=repr(e)[:200])) + '\n')
        f.flush()
        continue
    tables.PLANNING_S = 1e9
    c, tries = time.process_time(), []
    ways = table._goings(lambda: False)
    while len(tries) < 12:  # As many ways on either side, whatever the time.
        try:
            rep, going = next(ways, (None, None))
        except demo_recorder.Failed as e:
            tries.append(dict(why='ended: ' + str(e)))
            break
        if rep is None:
            break
        orders = np.array(going.recorder.requested[going.from_tick:], float)
        tries.append(dict(ok=rep['success'], why=rep.get('why'), kind=rep['kind'], ticks=len(orders), orders=hashlib.sha256(orders.tobytes()).hexdigest()[:16]))
    f.write(json.dumps(dict(name=j['name'], command=j['command'], tries=tries, cpu=round(time.process_time() - c, 1))) + '\n')
    f.flush()
