"""usage: run.sh loop_one.py find ATTEMPTS ATTEMPT AT.json      Moments of one failed play for continue_commands.py --at, by the rules of loop_moments.py, with the loop's own border (lifted: 10 mm) and one more moment:
   does not open   the piece is at its goal and on the table in the shut jaws, the plan does not open them, and the hand stands for the next second
Prints a JSON line: {moments, note}.
       run.sh loop_one.py check WORK   What of WORK/states (one play) may be taught: the audit's left-out.txt, look.txt, and the loop's own rules. Prints a JSON line for each answer: {saved, kind, command, pile, target, why}; why is null for a good one.
"""
import json
from pathlib import Path
import sys

import numpy as np

task = sys.argv[1]
if task == 'find':
    import loop_moments as rules
    import returns
    from extract import DATA
    from so101 import arm_planner as planner
    from so101.trajectory_data import load_trajectory

    LIFTED, SHUT = .010, .1
    returns.begin()
    arm, folder, name = returns.tools['arm'], Path(sys.argv[2]), sys.argv[3]
    row = next(row for row in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines()) if row['attempt'] == name)
    source = DATA.parent / row['recordings'] if row.get('recordings') else DATA
    moments, note = [], None
    if row['command'] == 'place':
        rec = load_trajectory(source / 'trajectories' / row['trajectory'], piles=DATA / 'piles', robots=DATA / 'robot')
        piece, goal = row['target'], np.asarray(row['goal'], float)
        cloud = planner.surface_points(rec.pile.part_bytes[piece])
        shape = lambda pose: cloud @ planner.rotation(pose[3:]).T + pose[:3]
        with np.load(folder / 'motion' / f'{name}.npz', allow_pickle=False) as file:
            times, joints, poses = file['time_s'], file['joint_positions_rad'].astype(float), file['body_poses_xyz_wxyz'][:, piece].astype(float)
        low = np.array([shape(pose)[:, 2].min() for pose in poses])
        up = np.flatnonzero(low - low[0] >= LIFTED)
        if not len(up):
            note = 'never lifted'
        else:
            moments, note = rules.tell(arm, row, folder, source)
            with np.load(folder / 'decisions' / f'{name}.npz', allow_pickle=False) as file:
                asked, plans = file['time_s'].astype(float), file['plan_rad'].astype(float)
            for time_s, plan in zip(asked, plans):
                frame = min(int(np.searchsorted(times, time_s - 1e-6)), len(times) - 1)
                then = min(frame + 30, len(times) - 1)
                if frame <= up[0] or then - frame < 20:
                    continue
                points, site = shape(poses[frame]), arm.site(joints[frame])
                held = np.linalg.norm(points - site[:3], axis=1).min() < rules.GRIPPED
                there = np.linalg.norm(planner.box_centre(points)[:2] - goal) <= .008 and points[:, 2].min() - planner.TABLE_Z < .005
                if held and there and plan[:, 5].max() < joints[frame, 5] + SHUT and np.linalg.norm(arm.site(joints[then])[:3] - site[:3]) < rules.STANDS:
                    moments = sorted([*moments, (time_s, 'does not open')])[:2]
                    break
            points = [shape(pose) for pose in poses]  # Once the piece lies at its goal with the hand off it, nothing is to be corrected any more, whatever the play was judged (262ce8a1); as near_miss.py finds it.
            lies = [np.linalg.norm(planner.box_centre(x)[:2] - goal) <= .008 and x[:, 2].min() - planner.TABLE_Z < .003 and np.linalg.norm(x - arm.site(q)[:3], axis=1).min() > .012 for x, q in zip(points, joints)]
            placed = next((k for k in range(up[0], len(lies) - 14) if all(lies[k:k + 15])), None)
            if placed is not None:
                kept = [moment for moment in moments if moment[0] < times[placed] - .5]  # Half a second before it lies there the piece was still to be put down.
                if len(kept) < len(moments):
                    note = f'{len(moments) - len(kept)} moments left out: the piece lies at its goal from {times[placed]:.1f} s'
                moments = kept
    else:
        moments, note = rules.tell(arm, row, folder, source)
    if moments:
        Path(sys.argv[4]).write_text(json.dumps({name: [[round(float(t), 4), what] for t, what in moments]}))
    print(json.dumps(dict(moments=[what for _, what in moments], note=note)))
else:
    import os
    if not os.environ.get('CHECKOUT'):  # Else the checkout has it itself.
        sys.path.insert(0, '/workspace/lego-loader/src')  # The trainer's rule for what a correction's entry must name.
    from so101.corrections import refusal
    from so101.sft_view import SftView, current, upcoming_piles
    from so101.trajectory_data import load_trajectory

    work, data = Path(sys.argv[2]), Path('/mnt/data/lego-planner-takeover/data')
    main, waiting = SftView(data / 'sft/revisions' / current(data / 'sft')), upcoming_piles(data / 'sft').values()
    left = json.loads((work / 'left-out.why.json').read_text())
    look = {name.split('/')[1] for name in (work / 'look.txt').read_text().split()}
    for path in sorted((work / 'states').glob('*.json')):
        for state in json.loads(path.read_text())['states']:
            for row in state['rows']:
                if not row.get('saved'):
                    print(json.dumps(dict(saved=None, kind=state['made'], why='no answer: ' + str(row.get('left_out') or row.get('why'))[:80])))
                    continue
                saved = Path(row['saved'])
                rec = load_trajectory(saved, piles=data / 'piles', robots=data / 'robot')
                tick, target = rec.doc['correction']['decision_tick'], rec.command['target_index']
                frame = int(np.searchsorted(rec['time_s'], tick * .002 - 1e-6))
                heights = rec['body_poses_xyz_wxyz'][frame:frame + 31, target, 2]
                falls = float(heights[0] - heights.min())  # Within a second. A piece that was let go before and lies on others stays where it is.
                phases = set(map(str, rec['tick_phase'][tick:]))
                why = '; '.join(left.get(saved.name, [])) or None
                if not why and saved.name in look:
                    why = 'another piece is moved over 80 mm or lies on the pushed one'
                if not why and rec.command['phrase'] == 'place' and falls > .010 and {'open', 'close'} & phases:
                    why = 'drops a lifted piece and grasps it anew'
                if not why and rec.command['phrase'] == 'place':  # Whatever hangs on the told piece at the start would be set down with it.
                    ways = rec['body_poses_xyz_wxyz'][frame:, :, :3].astype(float)
                    ways = ways[int(ways[:, target, 2].argmax()):]  # From where the told piece is highest: one that came up with it counts too, one that falls off on the way does not (262ce8a1).
                    ways = ways - ways[0]
                    down = -ways[-1][:, 2]
                    along = (np.linalg.norm(ways - ways[:, [target]], axis=2).max(0) < .03) & (down > .015)
                    along[target] = False
                    if down[target] > .015 and along.any():
                        why = 'another piece hangs on the told one and is set down with it'
                if not why and rec.command['phrase'] == 'place':
                    far = np.linalg.norm((rec['body_poses_xyz_wxyz'][-1, :, :3] - rec['body_poses_xyz_wxyz'][frame, :, :3]).astype(float), axis=1)
                    far[target] = 0
                    if far.max() > .080:  # The audit's own 80 mm count only what goes along with the hand.
                        why = 'another piece ends over 80 mm from where it lay'
                if not why and rec.command['phrase'] == 'place' and 'retract' in phases:  # drag_after.py: a piece that the leaving hand catches, or that topples once it is let go.
                    leaves = min(int(np.searchsorted(rec['time_s'], (tick + list(map(str, rec['tick_phase'][tick:])).index('retract')) * .002)), len(rec['time_s']) - 1)
                    was, ends = rec['body_poses_xyz_wxyz'][leaves, target].astype(float), rec['body_poses_xyz_wxyz'][-1, target].astype(float)
                    turn, shift = 2 * np.degrees(np.arccos(min(1., abs(float(was[3:] @ ends[3:]))))), np.linalg.norm(ends[:3] - was[:3])
                    if shift > .005 or turn > 15 and shift > .001:
                        why = 'the piece tips or slides after the hand has let go'
                why = why or refusal(rec.validate(), main, waiting) or None
                print(json.dumps(dict(saved=str(saved), kind=state['made'].split(': ', 1)[-1], command=rec.command['phrase'], pile=rec.doc['pile_id'], target=int(target), why=why)))
