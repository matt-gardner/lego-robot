"""drop_on_pile.py ENGINE [--piles N] [--seed S] [--far X Y] [K=V ...]: hand drops onto settled piles, no arm.

Per random training pile five pieces are lifted to 5-20 cm above the highest point below them and let go in random attitudes. Run
for 3 s. Reports pieces lost, still moving, overlaps (searched from nothing by the world's own cold query), and what far away
from the origin changes. Piles already used for tuning are left out.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
p = argparse.ArgumentParser(); p.add_argument('engine'); p.add_argument('--piles', type=int, default=12); p.add_argument('--seed', type=int, default=1)
p.add_argument('--far', type=float, nargs=2, default=(0., 0.)); p.add_argument('--only', nargs='*'); p.add_argument('--arm', action='store_true'); p.add_argument('--set', nargs='*', default=[])
a = p.parse_args()
os.environ.update(dict(x.split('=', 1) for x in a.set)); sys.path[:0] = [a.engine]
from one_tick import SETTINGS
for k, v in SETTINGS.items(): os.environ.setdefault(k, v)
import legophys
from types import SimpleNamespace
from so101 import arm_planner as planner, demo_recorder
from so101.demo_recorder import rotation
from so101.pile_state import load_pile
D = Path('/mnt/dockyard/lego-robot-data/data')
report = json.loads((D / 'sft/revisions' / json.loads((D / 'sft/CURRENT.json').read_bytes())['revision'] / 'collection.json').read_bytes())
kept_out = set(report.get('validation_piles', {})) | {x for s in json.loads((D / 'sft/held_piles.json').read_bytes()).values() for x in s}
tuned = {f'pile_{x}' for x in ('0113', '0265', '0308', '0179', '0538', '1387', '1830', '1002', '1215', '1101', '0914', '0892', '1934', '0331', '0934')}
trained = {r[0] for r in json.load(open('/tmp/slow/all.json'))} - kept_out - tuned
if a.arm:
    demo_recorder.engine = lambda *_, **__: legophys
    wide = json.loads(sorted((D / 'robot').glob('robot-6d84*.json'))[0].read_bytes())
    for thing in wide['description']['fixed']:
        if thing['kind'] == 'plane': thing['size'][:2] = [2.5, 2.5]
rng = np.random.default_rng(a.seed)
names = a.only or list(rng.permutation(sorted(trained))[:a.piles])
for name in names:
    pile = load_pile(D / 'piles' / name); g = np.random.default_rng([a.seed, int(name[5:])])
    n = len(pile.part_bytes); poses = np.array(pile.poses if hasattr(pile, 'poses') else pile.body_poses, float)
    clouds = [planner.surface_points(b) for b in pile.part_bytes]
    poses[:, :2] -= np.median(poses[:, :2], 0)
    up = g.permutation(n)[:min(5, n // 3)]
    tops = [c @ rotation(q[3:]).T + q[:3] for i, (c, q) in enumerate(zip(clouds, poses)) if i not in up]
    level = 0.
    for i in up:
        q = g.normal(size=4); q /= np.linalg.norm(q); c = clouds[i] @ rotation(q).T; at = g.uniform(-.05, .05, 2)
        below = max([t[np.linalg.norm(t[:, :2] - at, axis=1) < .03][:, 2].max(initial=-.003) for t in tops])
        level = max(level, below + g.uniform(.05, .2)); poses[i] = [*at, level - c[:, 2].min(), *q]
        level = (c[:, 2] + poses[i, 2]).max() + .002  # The next one starts above this one.
    poses[:, :2] += a.far
    w = None
    if a.arm:  # The robot at the origin on a table of 5 m, as on the simulator's open table.
        w = demo_recorder.build_world(SimpleNamespace(doc=wide), pile.part_bytes, poses, [])
    for raw, q in zip(pile.part_bytes, poses.tolist()) if w is None else ():
        if w is None: w = legophys.World.from_catalog_part(raw.decode(), xyz=q[:3], wxyz=q[3:])
        else: w.add_catalog_part(raw.decode(), q[:3], q[3:])
    low = lambda: min((c @ rotation(np.asarray(q)[3:]).T + np.asarray(q)[:3])[:, 2].min() for c, q in zip(clouds, w.poses())) + .003
    fast, sunk, took = 0., 0., 0.
    for k in range(60):
        b = time.thread_time(); w.step(25); took += time.thread_time() - b
        fast = max(fast, np.linalg.norm(np.asarray(w.velocities())[:, :3], axis=1).max()); sunk = min(sunk, low())
    e = np.asarray(w.poses()); w.step(100); f = np.asarray(w.poses()); moved = np.linalg.norm(f[:, :3] - e[:, :3], axis=1)
    over = sorted([(round(x[2] * 1e3, 2), x[0], x[1]) for x in w.current_contacts() if -20e-3 < x[2] < -.3e-3])[:3]
    lost = int((f[:, 2] < -.02).sum() + (np.linalg.norm(f[:, :2] - a.far, axis=1) > .6).sum())
    if os.environ.get('SAVE_END'): Path(os.environ['SAVE_END']).write_bytes(w.save())
    print(f'{name} {n:3d} pieces, {len(up)} dropped: lost {lost} | fastest {fast:.2f} m/s | lowest ever {sunk * 1e3:6.2f}, at the end {low() * 1e3:6.2f} mm | moving at the end {(moved > 1e-5).sum()} (most {moved.max() * 1e3:.3f} mm) | overlaps over 0.3 mm at the end {over} | {took / 3:.2f} s per s', flush=True)
