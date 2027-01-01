"""matt_cases.py : Matt's two starts of the tile and his plate, by the whole planner, with every try and its time."""
import json, time
from pathlib import Path
import numpy as np
from so101 import arm_planner as planner, demo_recorder
from so101.play import table as tables
from so101.play.piles import Piles


def main():
    home = Path('/mnt/dockyard/lego-robot-data'); piles = Piles(home / 'data', home / 'play/prepared/index.json')
    demo_recorder.engine(demo_recorder.REALTIME_ENGINE, home / 'data/engine')
    table = tables.Table(tables.on_wide_table(planner.Arm(str(piles.robot))))
    real = tables.command_continuation.goings
    def shown(command, begin, **state):
        def told():
            trial = begin(); told.arm = trial.demo.arm; return trial
        for report, going in real(command, told, **state):
            arm = told.arm; bodies = np.array(going.demo.world.poses())
            print(f"   {time.monotonic() - began:5.1f} s {getattr(arm.other_grasps, '__name__', 'usual'):13} shove {1e3 * arm.shover.touch if arm.shover else 0:.0f} {report['kind']:11} {report['success']} {report.get('why')}", flush=True)
            yield report, going
    tables.command_continuation.goings = shown
    state = json.load(open('/mnt/data/lego-planner-takeover/work/grasp-search/matt-plate-start-182646.json'))['state']
    tile = json.loads(Path('/tmp/audit/gg/tests/fixtures/tile_on_a_pile_from_two_starts.json').read_text())
    for name, kept, target in (('tile by hand', tile['by_hand'], 28), ('tile elsewhere', tile['elsewhere'], 28), ('plate', state, 69)):
        r = piles.record('pile_1283'); table.load(dict(parts=[r['raw'][p] for p in r['parts']], poses=r['poses'], walls=[]))
        table.q, table.jaw_set = np.array(kept['joints']), True; table._fresh(np.array(kept['bodies'])); print(name, flush=True)
        began = time.monotonic(); table.begin('place', target, kept['goal']); told = dict(done=False)
        while not told['done']: told = table.plan(lambda: time.monotonic() - began > 420)
        table.running = False; print('  =>', told['found'], told['tried'], round(time.monotonic() - began), 's', flush=True)


if __name__ == '__main__':
    main()
