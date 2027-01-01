"""near_matt.py STATE.json COUNT K N : closes and lifts from the hand that a page state shows, as it stands and a little around it, in full physics.

First his hand itself, 0 to 30 mm farther in; then random ones within 8 mm sideways, 0 to 30 mm in and about 12 degrees of it. Nothing is
filtered for room: the physics decides. The hands that hold are then looked for in every list of the planner.
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, '/tmp/audit/gs/scripts')
import find_missed_grasps as f
from so101 import all_grasps, arm_planner as planner, demo_recorder, grasp_continuation as g
from so101.play import table as tables
from so101.play.piles import Piles
home = Path('/mnt/dockyard/lego-robot-data'); piles = Piles(home / 'data', home / 'play/prepared/index.json')
demo_recorder.engine(demo_recorder.REALTIME_ENGINE, home / 'data/engine')
table = tables.Table(tables.on_wide_table(planner.Arm(str(piles.robot)))); arm = table.arm
d = json.load(open(sys.argv[1])); count, K, N = map(int, sys.argv[2:])
record, state = piles.record(d['scene']['pile']), d['state']; bodies, q0, target = np.array(state['bodies'], float), np.array(state['joints'], float), state['target']
table.load(dict(parts=[record['raw'][c] for c in record['parts']], poses=bodies, walls=[])); table.q, table.jaw_set = q0.copy(), True; table._fresh(bodies)
scene = planner.Scene(table.parts, bodies, []); piece, centre = planner.rotation(scene.poses[target][3:]), scene.centre(target)
def where(q):
    s = arm.site(q); t = planner.rotation(s[3:])
    return f'site in plate mm {((s[:3] - centre) @ piece * 1e3).round().tolist()} jaws along plate axes {(t[:, 0] @ piece).round(2).tolist()} fingers point {(-t[:, 2]).round(2).tolist()}'
print('same hand as the page', np.abs(arm.site(q0) - state['hand']).max(), 'walls of the pile', len(record['walls']), 'problem at start', table.problem(q0), 'contact at', arm.contact(arm.site(q0)[:3], planner.rotation(arm.site(q0)[3:]), g.Obstacles(scene, target).own), '\nhis hand', where(q0), flush=True)
def carry(q):
    """Straight from his hand to ``q`` with the jaws as he left them, closed, lifted: the page's verdict and what happened."""
    table.q, table.jaw_set = q0.copy(), True; table._fresh(bodies); table.begin('grasp', target)
    before, shut = np.array(table.demo.world.poses()), np.r_[q[:5], planner.CLOSED]
    steps = max(8, int(np.abs(q - q0).max() / .02))
    rows = [q0 + (q - q0) * k / steps for k in range(steps + 1)] + [q + (shut - q) * (k + 1) / 25 for k in range(25)] + [shut] * 10
    rise = g.straight_rise(arm, shut, .05) or g.straight_rise(arm, shut, .025)
    if not rise: return None
    rise = np.array([np.r_[r[:5], planner.CLOSED] for r in (shut, *rise)])
    rows += [np.array([np.interp(u, np.linspace(0, 1, len(rise)), c) for c in rise.T]) for u in np.linspace(0, 1, 45)]; rows += [rows[-1]] * 60
    last, told = rows[0], {}
    for row in rows:
        told = table.step(np.array([last, row])); last = row
        if 'ended' in told: break
    end = told.get('ended') or table.stop()['ended']; table.running = False
    moved = np.array(table.demo.world.poses()) - before; others = np.arange(len(moved)) != target
    p = end['progress']
    return dict(good=bool(end['success']), clean=bool(end['success']) and not (moved[others, 2] > f.CARRIED).any(), lift=round(p['most_lift_mm'], 1), pinched=p.get('pinched_ticks'), others=round(float(np.linalg.norm(moved[others, :3], axis=1).max()) * 1e3), up=int((moved[others, 2] > .01).sum()), why=end['reason'][:110])
down, side, along = (lambda t: (-t[:, 2], t[:, 0], t[:, 1]))(planner.rotation(arm.site(q0)[3:]))
rng, tries = np.random.default_rng(1), [(depth, 0., 0., np.zeros(5), None) for depth in (0., .005, .01, .015, .02, .025, .03)]
tries += [(rng.uniform(0, .03), *rng.uniform(-.008, .008, 2), np.r_[rng.uniform(-.1, .1), 0., 0., rng.uniform(-.2, .2), rng.uniform(-.25, .25)], rng.choice([q0[5], q0[5] + .2, 1.])) for _ in range(count)]
held, n = [], 0
for number, (depth, aside, by, turn, jaw) in list(enumerate(tries))[K::N]:
    start = q0 + np.r_[turn, 0.]
    start[5] = q0[5] if jaw is None else jaw
    there = arm.site(q0)[:3] + down * depth + side * aside + along * by
    q = g.move_hand(arm, start, there - arm.site(start)[:3])
    if q is None: print(number, 'out of reach', flush=True); continue
    q = np.r_[q[:5], start[5]]; told = carry(q); n += 1
    print(number, 'his hand' if jaw is None else 'near', f'in {depth * 1e3:.0f} side {aside * 1e3:.0f} along {by * 1e3:.0f} deg {np.degrees(turn[[0, 3, 4]]).round().tolist()} jaw {start[5]:.2f}', 'no way up' if told is None else told, flush=True)
    if told and told['good']: held.append((q, told)); print('   ', where(q), flush=True)
print('tried', n, 'held', len(held), flush=True)
near, off = (.006, math.radians(12)), lambda a, b: min(g.turn_between(a, b), g.turn_between(g.quaternion(planner.rotation(a) @ np.diag([-1., -1., 1.])), b))
obstacles = g.Obstacles(scene, target)
for name, limits, others in [('usual', None, None), ('exposed', None, all_grasps.exposed_first), *((f'shove {k}', l, None) for k, l in enumerate(tables.SHOVES, 1))]:
    arm.shover = limits and arm.shoving(**limits); seed, options = (others or g.recorded_grasps)(arm, scene, target, arm.site(q0))
    fits = sum(g.fit(arm, obstacles, o, seed, as_recorded=True) is not None for o in options)
    close = [sum(np.linalg.norm(o[1] - s[:3]) < near[0] and off(g.quaternion(o[2]), s[3:]) < near[1] for o in options) for s in (arm.site(q) for q, _ in held[:12])]
    print('list', name, len(options), 'fit', fits, 'near the held ones', close, flush=True)
