"""Pushes with the planner steering (it plans every further stroke from where the piece then lies), on training piles no constant was chosen on.

fresh_pushes.py plan OUT COUNT SEED ENGINE           one push on each of COUNT piles, saved as OUT/PILE.plan
fresh_pushes.py run PLAN ENGINE NAME [K=V ...]       carry one out; appends a line to OUT/NAME.jsonl
fresh_pushes.py sum OUT NAME NAME                    side by side
"""
import json, os, pickle, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts'))
DATA = Path('/mnt/dockyard/lego-robot-data/data')
# Piles whose states or recordings were looked at while the real-time step was made.
SEEN = {f'pile_{n}' for n in '0113 0265 1474 1086 1934 0740 0947 0138 0186 0212 0319 0366 0431 0601 0919 1872 1215 0946 1946 0907 1247 1387 1830 1002 1101 0914 0892 0331 0287 0308 0179 0538 1774 1526 0322 0584 0159 0119'.split()}


def plan(out, count, seed):
    import numpy as np
    import collect_trajectories as c
    from so101 import arm_planner as planner
    from so101.pile_state import load_pile
    rng = np.random.default_rng(seed); out.mkdir(parents=True, exist_ok=True); got = 0
    done = {f.stem for f in out.glob('*.plan')}  # Those planned already are kept.
    piles = sorted(set(c.usable_piles(DATA, None, fewest=10)) - SEEN - done); count -= len(done); arm = planner.Arm(str(DATA / 'robot' / c.ROBOT))
    print(len(piles), 'training piles to choose from', flush=True)
    for name in rng.permutation(piles):
        if got == count: break
        pile, began, found = load_pile(DATA / 'piles' / name), time.time(), None
        walls = [(centre, half) for centre, half, *_ in pile.static_boxes]; resting = planner.Scene(pile.part_bytes, pile.poses, [])
        for target in planner.target_order(resting.clouds, 'push', rng):
            if found or time.time() - began > 90: break
            if planner.covered(resting, target): continue
            azimuth, radius = rng.uniform(-planner.AZIMUTH, planner.AZIMUTH), rng.uniform(*planner.REACH)
            for turn in rng.uniform(-np.pi, np.pi, 30):
                scene = planner.place_scene(pile.part_bytes, pile.poses, walls, target, azimuth, radius, turn)
                if planner.base_is_clear(arm, scene): break
            else: continue
            try: p = planner.PLANNERS['push'](arm, scene, target, rng)
            except planner.NoPlan: continue
            if not p.get('blocked'): found = int(target), scene, p
        if found:
            got += 1; (out / f'{name}.plan').write_bytes(pickle.dumps((str(name), *found))); print(name, len(pile.poses), 'pieces', flush=True)


def run(file, engine, label, settings):
    from one_tick import SETTINGS
    os.environ.update(SETTINGS | settings); sys.path.insert(0, engine)
    import legophys
    import numpy as np
    from so101 import arm_planner as planner, demo_recorder
    demo_recorder.engine = lambda *a, **k: legophys
    name, target, scene, p = pickle.loads(file.read_bytes())
    if jitter := int(os.environ.get('JITTER', 0)):  # The same push again with every piece moved by about 2 um: the table's size changes nothing any more.
        scene.poses[:, :2] += np.random.default_rng(jitter).normal(0, 2e-6, (len(scene.poses), 2))
    arm = planner.Arm(str(next((DATA / 'robot').glob('robot-6d84*.json'))))
    if table := float(os.environ.get('TABLE', 0)):  # Half its width in m; the play page has 5, recordings 0.6.
        for thing in arm.robot.doc['description']['fixed']:
            if thing['kind'] == 'plane': thing['size'][:2] = [table, table]
    demo = demo_recorder.Demonstration(arm, scene, 'push', target, p)
    # When the two jaws first press the piece from opposing sides, in which phase, and with what forces (N).
    recorder, pinches, ticks, measure = demo.recorder, [], [0], demo.recorder._measure
    # How often (every fifth tick is looked at) the hand touches the robot's own base, and how far the piece rose in the first stroke (mm).
    base, rise, low = [0, None], [0.], [None]
    def watched():
        before = recorder.pinched; measure(); ticks[0] += 1
        if ticks[0] % 5 == 0:
            z = demo.world.poses()[target][2] * 1e3
            if low[0] is None: low[0] = z
            if demo.strokes == 0: rise[0] = max(rise[0], z - low[0])
            if hasattr(demo.world, 'current_self_contacts') and any({int(c[0]), int(c[1])} in ({4, 0}, {5, 0}) for c in demo.world.current_self_contacts()):
                base[0] += 1; base[1] = base[1] or [ticks[0], str(recorder.phase), demo.strokes]
        if recorder.pinched > before and len(pinches) < 3:
            force = {4: np.zeros(3), 5: np.zeros(3)}
            for kind, link, _, impulse in recorder._contacts()[0]:
                if kind == 'arm' and link in force: force[link] = force[link] + np.asarray(impulse) / .002
            pinches.append([ticks[0], str(recorder.phase), *(np.round(force[k], 3).tolist() for k in (4, 5))])
    recorder._measure = watched
    try: good, report = demo.run()
    except demo_recorder.Failed as error: good, report = False, dict(failure=str(error))
    except Exception as error: good, report = False, dict(failure=f'{type(error).__name__}: {error}'[:200], broke=True)
    start, now = np.asarray(demo.recorder.start, float)[:, :3], np.asarray(demo.world.poses(), float)[:, :3]
    gone = (now[:, 2] < start[:, 2].min() - .003) | (np.linalg.norm(now - start, axis=1) > .4) | ~np.isfinite(now).all(1)
    row = dict(pile=name, target=target, pieces=len(scene.poses), table=table, jitter=jitter, pinch_from=pinches, base_looks=base[0], base_first=base[1], rise_first_mm=rise[0], success=bool(good), strokes=demo.strokes, lost=int(gone.sum()),
               goal_mm=float(np.linalg.norm(np.asarray(demo.centre())[:2] - p['goal']) * 1e3), arm_depth_mm=demo.world.arm_depth() * 1e3,
               report={k: v for k, v in report.items() if isinstance(v, (int, float, str, bool))})
    with open(file.parent / f'{label}.jsonl', 'a') as f: f.write(json.dumps(row, default=float) + '\n')


def summary(out, names):
    rows = {n: {r['pile']: r for r in map(json.loads, open(out / f'{n}.jsonl'))} for n in names}
    for k in sorted(set().union(*rows.values())):
        print(k, *('| ' + n + (': -' if k not in rows[n] else ': {} {:5.1f} mm {} strokes lost {} {}'.format('ok  ' if (r := rows[n][k])['success'] else 'FAIL', r['goal_mm'], r['strokes'], r['lost'], '' if r['success'] else str(r['report'].get('failure', ''))[:60])) for n in names))
    both = set.intersection(*map(set, rows.values()))
    for n in names: print(n, sum(rows[n][k]['success'] for k in both), 'of', len(both), 'reach the goal; pieces lost', sum(rows[n][k]['lost'] for k in both), '| broke', sum(bool(rows[n][k]['report'].get('broke')) for k in both))


if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'plan': sys.path.insert(0, a[5]); plan(Path(a[2]), int(a[3]), int(a[4]))
    elif a[1] == 'run': run(Path(a[2]), a[3], a[4], dict(s.split('=', 1) for s in a[5:]))
    else: summary(Path(a[2]), a[3:])
