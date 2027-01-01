"""where_time.py : for Matt's tile from elsewhere, his plate, and two pieces that are not found: seconds of every try by part, and how far another piece came along.

Parts: list (making and ordering hands), fit, way (recorded_way, way_to, way_in), physics (ticks of the recorder), rest.
"""
import collections, json, time
from pathlib import Path
import numpy as np
from so101 import any_grasps, arm_planner as planner, demo_recorder, grasp_continuation as g
from so101.play import table as tables
from so101.play.piles import Piles

spent, depth = collections.Counter(), []


def timed(where, name, part):
    real = getattr(where, name)
    def wrapped(*a, **k):
        began = time.monotonic(); depth.append(0.)
        try:
            return real(*a, **k)
        finally:
            whole = time.monotonic() - began; inner = depth.pop(); spent[part] += whole - inner
            if depth: depth[-1] += whole
    setattr(where, name, wrapped)


def main():
    home = Path('/mnt/dockyard/lego-robot-data'); piles = Piles(home / 'data', home / 'play/prepared/index.json')
    demo_recorder.engine(demo_recorder.REALTIME_ENGINE, home / 'data/engine')
    table = tables.Table(tables.on_wide_table(planner.Arm(str(piles.robot))))
    print('CARRIED_ALONG m', planner.CARRIED_ALONG)
    for name in ('recorded_grasps', 'nearest_grasps'): timed(g, name, 'list')
    timed(any_grasps, '_ranked', 'list'); timed(tables.all_grasps, 'exposed_first', 'list')
    timed(g, 'fit', 'fit')
    for name in ('recorded_way', 'way_to', 'way_in', 'small_way'): timed(g, name, name)
    timed(planner.Arm, 'reaches', 'reaches'); timed(planner, 'carry_path', 'carry_path')
    timed(demo_recorder.Recorder, 'tick', 'physics')
    real, before = tables.command_continuation.goings, collections.Counter()
    along = [0.]; real_along = planner.carried_along
    def measured(*a, **k):
        out = real_along(*a, **k); along.append(float(np.max(out))); return out
    planner.carried_along = measured
    def shown(command, begin, **state):
        arms = []
        def told():
            trial = begin(); arms.append(trial.demo.arm); return trial
        mark = time.monotonic()
        for report, going in real(command, told, **state):
            now = time.monotonic(); parts = {k: round(v - before[k], 1) for k, v in spent.items() if v - before[k] > .05}; before.update({k: v - before[k] for k, v in spent.items()})
            arm = arms[-1]; print(f"   {now - began:6.1f} s, this try {now - mark:5.1f} {getattr(arm.other_grasps, '__name__', 'usual'):13} shove {1e3 * arm.shover.touch if arm.shover else 0:.0f} {report['success']} {report.get('why')} {parts}", flush=True); mark = now
            yield report, going
    tables.command_continuation.goings = shown
    tile = json.loads(Path('/tmp/audit/gg/tests/fixtures/tile_on_a_pile_from_two_starts.json').read_text())
    for name, kept, target, command in (('pile_1283', tile['elsewhere'], 28, 'place'), ('pile_0186', None, 68, 'grasp'), ('pile_1073', None, 96, 'grasp')):
        r = piles.record(name); table.load(dict(parts=[r['raw'][p] for p in r['parts']], poses=r['poses'], walls=[])); print(name, target, flush=True)
        if kept: table.q, table.jaw_set = np.array(kept['joints']), True; table._fresh(np.array(kept['bodies']))
        start = collections.Counter(spent); began = time.monotonic(); table.begin(command, target, kept and kept['goal']); told = dict(done=False)
        while not told['done']: told = table.plan(lambda: time.monotonic() - began > 240)
        table.running = False; whole = time.monotonic() - began; parts = {k: round(spent[k] - start[k], 1) for k in spent}
        print('  =>', told['found'], told['tried'], round(whole, 1), 's', parts, 'rest', round(whole - sum(parts.values()), 1), flush=True)


if __name__ == '__main__':
    main()
