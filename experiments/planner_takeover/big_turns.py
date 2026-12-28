"""What the states have in common at which a model plans over 10 degrees of roll although the hand is right (15/15 mm, 5 degrees), and what is taught 15 to 40 mm off. One process, reading only."""
import json, sys
from pathlib import Path
import numpy as np
sys.path[:0] = [f'/workspace/lego-planner/{p}' for p in ('experiments/planner_takeover', 'src', 'scripts')]
import place_error
from from_rest import Judge
from closing_windows import one as window
from so101 import arm_planner as planner, command_continuation as continuation
from so101.trajectory_data import load_trajectory
import turned_near_piece as near

E = Path('/mnt/data/lego-planner-takeover'); R = E / 'results/r1-compare'
place_error.begin(E / 'data')
arm = place_error.ARM
q = lambda v: '/'.join(f'{x:.1f}' for x in np.percentile(v, [25, 50, 75])) if len(v) else '-'
rows = json.loads((R / 'hands-all.json').read_text()) + json.loads((R / 'hands-r2.json').read_text())
out, known = [], {}
for name in ('clean-exact', 'dagger2-exact'):
    folder = E / 'other-commands/r1-compare' / name
    lines = {(l['start'], l['repeat']): l for l in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines())}
    for r in rows:
        if r['run'] != name:
            continue
        right = [k for k, p in enumerate(r['plans']) if p['hand'] and p['hand']['level'] <= 15 and p['hand']['high'] <= 15 and p['hand']['turn'] <= 5]
        big = [k for k in right if abs(r['plans'][k]['roll_to'] - r['plans'][k]['roll']) > 10]
        rest = [k for k in right if k not in big]
        chosen = big + rest[len(rest) // 2:len(rest) // 2 + 1]  # Of the others one an attempt.
        if not chosen:
            continue
        line = lines[r['start'], r['repeat']]
        recording = known.setdefault(line['trajectory'], load_trajectory(E / 'data/trajectories' / line['trajectory'], piles=E / 'data/piles', robots=E / 'data/robot'))
        motion, plans = np.load(folder / 'motion' / f"{line['attempt']}.npz"), np.load(folder / 'decisions' / f"{line['attempt']}.npz")
        poses, times, joints, target = motion['body_poses_xyz_wxyz'].astype(float), motion['time_s'], motion['tick_joint_positions_rad'].astype(float), line['target']
        for k in chosen:
            tick = round(float(plans['time_s'][k]) / .002)
            now = poses[min(len(times) - 1, int(np.searchsorted(times, tick * .002 - 1e-6)))]
            scene = planner.Scene(recording.pile.part_bytes, now, recording.static_boxes)
            hand = arm.site(joints[tick])
            cloud = scene.clouds[target]
            flat = cloud[:, :2] - cloud[:, :2].mean(0)
            axes = np.linalg.eigh(flat.T @ flat)[1]
            size = np.sort(np.ptp(flat @ axes, axis=0) * 1e3)
            obstacles, fits, judge = continuation.Obstacles(scene, target) if hasattr(continuation, 'Obstacles') else None, [], Judge(recording, target)
            judge(now, joints[tick])
            for option in near.continuation.nearest_grasps(arm, scene, target, hand, joints[tick]) if hasattr(near, 'continuation') else ():
                pass
            other = {}
            from from_rest import continuation as grasping
            for option in grasping.nearest_grasps(arm, scene, target, hand, joints[tick]):
                turn = np.degrees((near.closing_way(option[2]) - near.closing_way(planner.rotation(hand[3:])) + np.pi / 2) % np.pi - np.pi / 2)
                key = round(turn / 15)
                if key in other or len(other) > 6 or np.linalg.norm(option[1] - hand[:3]) > .03:
                    continue
                if grasping.fit(arm, judge.obstacles, option, joints[tick]) is not None:
                    other[key] = round(float(turn), 1)
            p = r['plans'][k]
            before = r['plans'][k]['roll'] - r['plans'][k - 1]['roll'] if k else 0.
            out.append(dict(run=name, start=r['start'], repeat=r['repeat'], k=k, big=k in big, success=r['success'], pixels=int(planner.WristViewAside(arm, scene).seen(joints[tick], now)[target]) // 4, long=float(size[1]), wide=float(size[0]), tall=float(np.ptp(cloud[:, 2]) * 1e3),
                            before=before, plan=p['roll_to'] - p['roll'], moved=p['moved'], hand=p['hand'], aim=p['aim'], others=sorted(other.values()), pieces=len(now), jaw=float(joints[tick, 5]), s=p['s']))
(R / 'big-turns.json').write_text(json.dumps(out))
for name in ('clean-exact', 'dagger2-exact'):
    for big in (True, False):
        s = [x for x in out if x['run'] == name and x['big'] is big]
        far = [any(20 < abs(t) for t in x['others']) for x in s]
        toward = [any(abs(t - x['plan']) <= 10 for t in x['others'] if abs(t) > 10) for x in s]
        print(name, 'BIG' if big else 'others', len(s), '| pixels', q([x['pixels'] for x in s]), 'under 150:', sum(x['pixels'] < 150 for x in s), '| piece long', q([x['long'] for x in s]), 'wide', q([x['wide'] for x in s]), 'tall', q([x['tall'] for x in s]), 'nearly square (<1.3)', f"{np.mean([x['long'] < 1.3 * x['wide'] for x in s]):.0%}",
              '| another fitting grasp over 20 deg away', f'{np.mean(far):.0%}', 'plan goes there (10 deg)', sum(toward), '| rolled over 5 deg in the half second before', f"{np.mean([abs(x['before']) > 5 for x in s]):.0%}", 'plan goes back against it', sum(abs(x['before']) > 5 and x['before'] * x['plan'] < 0 for x in s), 'on with it', sum(abs(x['before']) > 5 and x['before'] * x['plan'] > 0 for x in s),
              '| piece pushed over 3 mm', f"{np.mean([x['moved'] > 3 for x in s]):.0%}", 'level', q([x['hand']['level'] for x in s]), 'high', q([x['hand']['high'] for x in s]), 'pieces', q([x['pieces'] for x in s]), flush=True)
print('\n(1) taught 15 to 40 mm beside, up to 40 mm above, over 0.3 s before the closing: degrees turned within the next 50 rows')
new = []
for name in ('dagger-1', 'dagger-1-rest', 'dagger-2'):
    kinds, use = (json.loads((E / 'results' / name / f'{n}.json').read_text()) for n in ('kinds', 'use'))
    new += [window(dict(folder=row['folder'])) for key, row in use.items() if 'held up' not in kinds[key]]
old = [r for r in json.loads((R / 'windows.json').read_text()) if r['set'] == 'None' and r['command'] == 'grasp' and r['moment'] != 'close and lift' and r['closes'] is not None]
for name, some in (('new', new), ('old', old)):
    for low, high in ((0, 15), (15, 40)):
        turn, left = [], []
        for r in some:
            for k, look in enumerate(r['looks'] or []):
                if low <= look[1] <= high and look[2] <= 40 and look[0] > 9 and k % 5 == 0:
                    turn.append(abs(look[3] - r['looks'][min(k + 49, len(r['looks']) - 1)][3])); left.append(look[3])
        print(f'{name} {low}-{high} mm: {len(turn)} windows from {len(some)} recordings; turn asked {q(turn)}, over 15 deg {np.mean(np.array(turn) > 15):.0%}, over 45 {np.mean(np.array(turn) > 45):.0%}; turn error {q(left)}')
