"""hand_facts.py OUT.jsonl : which random hands hold, on pieces of crowded piles outside the 12 of the miss count. All are carried out, not only until one holds.

To learn what a good hand looks like, so that the search can try those first. The pieces of the miss count must not be used for that.
"""
import json, sys, time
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
def main(out):
    crowded = sorted(row['pile'] for row in piles.rows() if row['pieces'] >= 80)
    for name in [crowded[i] for i in np.random.default_rng(0).permutation(len(crowded))][12:32]:
        r = piles.record(name); table.load(dict(parts=[r['raw'][p] for p in r['parts']], poses=r['poses'], walls=[]))
        bodies = np.array(table.state()['bodies']); scene = planner.Scene(table.parts, bodies, [])
        targets = [i for i in range(len(bodies)) if np.linalg.norm(scene.centre(i)[:2]) > .14 and table.within_reach(scene.centre(i)) and planner.covered(scene, i) <= 2]
        for target in np.random.default_rng([1, int(name[5:])]).permutation(targets)[:2]:
            target, rng = int(target), np.random.default_rng([1, int(name[5:]), int(target)])
            had = sum((row['pile'], row['target']) == (name, target) for row in map(json.loads, open(sys.argv[1])))  # From a run that was stopped: the same hands in the same order.
            some, room = f.hands(table.arm, scene, target, rng, 15000, 16, 40.) if had < 16 else ([], 0)
            for hand in some[had:]:
                began = time.monotonic(); good, moved = f.holds(table, bodies, target, hand['way'])
                up = np.delete(np.array(table.demo.world.poses())[:, 2] - bodies[:, 2], target)
                out.write(json.dumps(dict(pile=name, target=target, site=hand['site'].tolist(), pitch=hand['pitch'], meets=hand['meets'], opened=hand['opened'], good=good, moved=moved, others_up=int((up > .01).sum()), seconds=round(time.monotonic() - began, 1))) + '\n'); out.flush()
            print(name, target, r['names'][target][:30], 'room', room, 'hands', len(some), flush=True)


if __name__ == '__main__':  # The process that ``piles.rows`` starts reads this file too.
    with open(sys.argv[1], 'a') as file:
        main(file)
