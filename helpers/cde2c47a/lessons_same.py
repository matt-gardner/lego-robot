"""lessons_same.py OUT.json : every try of the planner with lessons=True from a few starts, as digests of the joint orders and the reports. Run on two checkouts and compare. Nothing is kept as training data."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
from so101 import arm_planner as planner, command_continuation, demo_recorder
from so101.play import table as tables
from so101.play.piles import Piles


def main():
    home = Path('/mnt/dockyard/lego-robot-data'); piles = Piles(home / 'data', home / 'play/prepared/index.json')
    demo_recorder.engine(demo_recorder.REALTIME_ENGINE, home / 'data/engine')
    arm = tables.on_wide_table(planner.Arm(str(piles.robot))); arm.lessons = True
    table, found = tables.Table(arm), {}
    for name, targets in (('pile_1087', 2), ('pile_0401', 2), ('pile_1282', 2), ('pile_1322', 2)):
        r = piles.record(name); table.load(dict(parts=[r['raw'][p] for p in r['parts']], poses=r['poses'], walls=[])); bodies = np.array(table.state()['bodies']); scene = planner.Scene(table.parts, bodies, [])
        able = [i for i in range(len(bodies)) if .16 < np.linalg.norm(scene.centre(i)[:2]) < .3 and planner.covered(scene, i) == 0]
        for target in map(int, np.random.default_rng(3).permutation(able)[:targets]):
            over = planner.Arm.ik(arm, scene.centre(target) + [0., 0., .05], 0., arm.home)
            for where, q in (('home', table.home), ('above', None if over is None else np.r_[over, .3])):
                for command in ('grasp', 'place'):
                    if q is None or where == 'above' and table.problem(q, bodies): continue
                    goal = [.22, .12] if command == 'place' else None
                    try:
                        table.q, table.jaw_set = np.array(q), where == 'above'; table._fresh(bodies); table.begin(command, target, goal)
                    except tables.Refused: continue
                    snapshot, rows = table.snapshot, []
                    begin = lambda: command_continuation.start_command(snapshot.begin(), command, target, goal, True)
                    for report, going in command_continuation.goings(command, begin, tries=2):
                        assert going.arm.lessons
                        orders = np.array(going.recorder.requested[going.from_tick:], float)
                        rows.append([report['kind'], bool(report['success']), report.get('why'), len(orders), hashlib.sha256(orders.tobytes()).hexdigest()[:16]])
                    table.running = False; found[f'{name} {target} {where} {command}'] = rows; print(name, target, where, command, [(r[0], r[1], r[3]) for r in rows], flush=True)
    Path(sys.argv[1]).write_text(json.dumps(found))


if __name__ == '__main__':
    main()
