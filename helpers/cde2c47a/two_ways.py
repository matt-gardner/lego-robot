"""two_ways.py : the same hands carried out by the simple test (straight in along the fingers, close, lift) and by the planner (its own way, closing and lift).

KNOWN: hands of facts.jsonl that held in the simple test. TOP: the first of the new list that fit. What fails only with the planner is not the hand's fault.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/tmp/audit/gs/scripts')
import find_missed_grasps as f
from so101 import any_grasps, arm_planner as planner, command_continuation, demo_recorder, grasp_continuation as g
from so101.play import table as tables
from so101.play.piles import Piles


def main():
    home = Path('/mnt/dockyard/lego-robot-data'); piles = Piles(home / 'data', home / 'play/prepared/index.json')
    demo_recorder.engine(demo_recorder.REALTIME_ENGINE, home / 'data/engine')
    table = tables.Table(tables.on_wide_table(planner.Arm(str(piles.robot)))); arm = table.arm
    rows = [json.loads(line) for line in open('/tmp/audit/facts.jsonl')]
    for name, target in list(dict.fromkeys((row['pile'], row['target']) for row in rows))[:6]:
        r = piles.record(name); table.load(dict(parts=[r['raw'][p] for p in r['parts']], poses=r['poses'], walls=[])); bodies = np.array(table.state()['bodies'])
        scene = planner.Scene(table.parts, bodies, []); obstacles = g.Obstacles(scene, target); seed, options = any_grasps.any_hand(arm, scene, target, None); cloud = scene.clouds[target]
        def simple(option, fit):
            q = np.r_[fit['grip'], fit['opened']]; turn, way = planner.rotation(arm.site(q)[3:]), []
            for back in np.linspace(f.BACK, 0., f.WAY):
                move = g.move_hand(arm, q, turn[:, 2] * back)
                if move is None: return 'no way straight in'
                way.append(np.r_[move[:5], fit['opened']])
            blocked = any(arm.hits(q, obstacles.others, touch=True) for q in way)
            return ('way blocked, ' if blocked else '') + ('HOLDS' if f.holds(table, bodies, target, way)[0] else 'no')
        def planned(option):
            table.q, table.jaw_set = np.array(table.home), False; table._fresh(bodies); table.begin('grasp', target)
            trial = command_continuation.start_command(table.snapshot.begin(), 'grasp', target, None, True); trial.demo.arm.other_grasps = lambda *a: (seed, [option]); trial.demo.arm.avoid = ()
            report = next(iter(command_continuation.goings('grasp', lambda: trial, tries=1)))[0]; trial.demo.arm.other_grasps = None; table.running = False
            return 'HOLDS' if report['success'] else report['why'], {k: round(v, 1) for k, v in report.items() if k in ('slip_mm', 'rise_mm', 'drift_mm', 'pushed_mm')}
        cases = [('KNOWN', (0., np.array(row['site'][:3]), planner.rotation(row['site'][3:]), None, None, row['pitch'])) for row in rows if (row['pile'], row['target']) == (name, target) and row['good']][:3]
        print(name, target, r['names'][target][:30], flush=True)
        for kind, (cost, site, turn, _, _, pitch) in cases:
            pan = -np.arctan2(site[1], site[0] - any_grasps.SHOULDER); lean = arm.lean(np.r_[pan, np.asarray(arm.home)[1:5], 0.], pitch); flat = lean.T @ turn
            option = (0., site, turn, lean, float(np.arctan2(flat[1, 0], flat[0, 0])), pitch); fit = g.fit(arm, obstacles, option, seed, as_recorded=True)
            print('  ', kind, 'not fit' if fit is None else (simple(option, fit), planned(option)), 'worth', round(any_grasps.hold(cloud, any_grasps.surface(cloud, obstacles.own), obstacles.own.query_ball_point(site, .04), site, turn), 2), flush=True)
        done = 0
        for option in options:
            if (fit := g.fit(arm, obstacles, option, seed, as_recorded=True)) is None: continue
            print('   TOP  ', simple(option, fit), planned(option), 'lean', round(np.degrees(option[5])), 'opened', round(fit['opened'], 2), 'meets', round(fit['meets'], 2), 'raised mm', round((fit['site'][2] - option[1][2]) * 1e3, 1), flush=True); done += 1
            if done == 6: break


if __name__ == '__main__':
    main()
