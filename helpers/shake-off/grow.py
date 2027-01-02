"""grow.py : one long-lived process, as the page is: memory after each of many searches in a row (grasp), one pile after another; and peak of each."""
import ctypes, gc, json, sys, time
from pathlib import Path
import numpy as np
from so101 import arm_planner as planner, demo_recorder, any_grasps, all_grasps, finger_room
from so101.play import table as tables
from so101.play.piles import Piles
home = Path('/mnt/dockyard/lego-robot-data'); piles = Piles(home / 'data', home / 'play/prepared/index.json')
demo_recorder.engine(demo_recorder.REALTIME_ENGINE, home / 'data/engine')
table = tables.Table(tables.on_wide_table(planner.Arm(str(piles.robot))))
def mem(field):
    return int(next(l for l in open('/proc/self/status') if l.startswith(field)).split()[1]) / 1e6
state = json.load(open('/mnt/data/lego-planner-takeover/work/grasp-search/matt-plate-start-182646.json'))['state']
rows = [json.loads(line) for part in (0, 1) for line in open(f'/workspace/lego-robot/helpers/cde2c47a/before-{part}.jsonl')]
jobs = [('pile_1283', 69, 'place')] * 3 + [(r['pile'], r['target'], 'grasp') for r in rows[::4]] + [('pile_1283', 69, 'place')]
for pile, target, command in jobs:
    r = piles.record(pile); table.load(dict(parts=[r['raw'][p] for p in r['parts']], poses=r['poses'], walls=[]))
    if command == 'place': table.q, table.jaw_set = np.array(state['joints']), True; table._fresh(np.array(state['bodies']))
    open('/proc/self/clear_refs', 'w').write('5')  # Resets the peak.
    began = time.monotonic(); table.begin(command, target, state['goal'] if command == 'place' else None); told = dict(done=False)
    while not told['done']: told = table.plan(lambda: time.monotonic() - began > 60)
    table.running = False; a = table.arm; now = mem('VmRSS'); peak = mem('VmHWM'); gc.collect(); collected = mem('VmRSS'); ctypes.CDLL('libc.so.6').malloc_trim(0)
    print(pile, target, command, told['found'], told['tried'], f'peak {peak:.2f} after {now:.2f} collected {collected:.2f} trimmed {mem("VmRSS"):.2f} GB', dict(known=len(a.known), solved=len(a.solved), dropped=len(a.dropped), shoved=len(a.shoved), kept=len(any_grasps.KEPT)), flush=True)
