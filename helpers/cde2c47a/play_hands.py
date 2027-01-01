"""play_hands.py PLAY SAMPLES MOST: from a play's start, the random hands that hold its piece by the page's own verdict. Does not stop at the first."""
import json, math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, '/tmp/audit/gs/scripts')
import find_missed_grasps as f
from so101 import arm_planner as planner, demo_recorder
from so101.play import table as tables
from so101.play.piles import Piles
home = Path('/mnt/dockyard/lego-robot-data'); piles = Piles(home / 'data', home / 'play/prepared/index.json')
demo_recorder.engine(demo_recorder.REALTIME_ENGINE, home / 'data/engine')
table = tables.Table(tables.on_wide_table(planner.Arm(str(piles.robot))))
p = next(x for x in sorted((home / 'play/plays').iterdir()) if x.name.endswith(sys.argv[1]))
d, m = json.load(open(p / 'play.json')), np.load(p / 'motion.npz')
print({k: v for k, v in d.items() if not isinstance(v, (list, dict))}, 'base', d.get('base'), d['ended'], flush=True)
record, bodies, target = piles.record(d['pile']), m['body_poses_xyz_wxyz'][d['first']].astype(float), d['ended']['target']
table.load(dict(parts=[record['raw'][c] for c in record['parts']], poses=bodies, walls=[])); table._fresh(bodies)
scene = planner.Scene(table.parts, bodies, [])
print('centre', scene.centre(target), 'others above', planner.covered(scene, target), 'size mm', np.ptp(scene.clouds[target] @ planner.rotation(scene.poses[target][3:]), axis=0) * 1e3, 'up', planner.rotation(scene.poses[target][3:])[2], flush=True)
began = time.monotonic(); some, room = f.hands(table.arm, scene, target, np.random.default_rng(0), int(sys.argv[2]), int(sys.argv[3]), 240.)
print('room', room, 'free', len(some), round(time.monotonic() - began), 's', flush=True)
piece = planner.rotation(scene.poses[target][3:])
for n, hand in enumerate(some):
    good, moved = f.holds(table, bodies, target, hand['way']); turn = planner.rotation(hand['site'][3:])
    print(n, 'HOLDS' if good else 'no', 'lean', round(math.degrees(hand['pitch'])), 'askew', round(math.degrees(math.acos(min(1, np.abs(turn[:, 0] @ piece).max())))), 'closes along axis', int(np.abs(turn[:, 0] @ piece).argmax()), 'other moved mm', round(moved * 1e3, 1), 'site in piece mm', ((hand['site'][:3] - scene.centre(target)) @ piece * 1e3).round().tolist(), 'joints', hand['way'][-1].round(3).tolist(), flush=True)
