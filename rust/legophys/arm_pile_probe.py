"""Primitive-3001 after-100 drop pile (fasttests arm_pick scene setup): pile state
after settling, then start_pick target. usage: arm_pile_probe.py (wheel on PYTHONPATH)"""
import json, os, sys
import numpy as np
import legophys
root = '/workspace/lego-physics-fasttests/outputs/solid_brick_v1/after-100'
if not os.path.exists(root):
    root = '/mnt/dockyard/lego-robot-data/outputs/solid_brick_v1/after-100'
w = legophys.World.primitive_3001()
step = 0
zmax = []
for ev in json.load(open(os.path.join(root, 'drops.json')))['events']:
    target = round(500 * ev['simulation_time_s'])
    w.step(target - step)
    step = target
    w.add_event(json.dumps(ev['placements']))
for chunk in range(13):
    w.step(100)
    P = np.asarray(w.poses())
    zmax.append(round(float(P[:, 2].max() * 1e3), 1))
print('max z mm per 100 ticks', zmax)
P = np.asarray(w.poses())
top = np.argsort(-P[:, 2])[:5]
print('highest bodies', [(int(i) + 1, np.round(P[i, :3] * 1e3, 1).tolist()) for i in top])
w.start_pick('/mnt/dockyard/lego-robot-data/lego-canonical/piles/assets/robot-model/so101.xml', accessible=True, paired=True)
tgt, _ = w.pick_state()
print('target', tgt, np.round(np.asarray(w.poses())[tgt - 1] * 1e3, 2).tolist())
