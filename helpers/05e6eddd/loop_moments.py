"""usage: loop_moments.py LOOP   Moments for the planner in other-commands/LOOP/attempts, the model's own plays: LOOP/moments/failed.json and fair.json ({attempt: [[seconds, what], ...]} for continue_commands.py --at), grasp-failed.txt for 21f1f7ff, report.txt.

Failed places and pushes: at most two moments each. Of the others every fifth in the order of play (``fair``): the first moment of the same kind of question, chosen without looking at how it went on.
PLACE, while the piece is in the hand: the first plan that is wrong, as the plan says it (the piece moves with the hand as it is held):
  opens beside    the jaws open with the piece over 10 mm beside the goal
  goes wrong      after the whole plan (1.6 s) the piece is over 10 mm farther from the goal than now, and over 15 mm from it
  lowers beside   it comes within 8 mm of the table over 10 mm beside the goal, and goes down over 8 mm for that
  loses it        the piece leaves the hand over 10 mm beside the goal before the next decision, the jaws not told to open
  stands          the piece hardly moves in this plan (under 5 mm) and not in the next second, over 10 mm beside or over 8 mm above the goal
and after that: let go beside   the first plan with the piece out of the hand, over 10 mm beside its goal
PUSH: wrong way   the piece is pushed over 5 mm until the decision after next, over 60 degrees off the way to its goal
      passes beside   the plan leads the low hand from behind the piece to beyond it, past its side, and the piece stays
      stands      the hand moves under 8 mm in a second, the piece over 10 mm from its goal
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

import returns
from extract import DATA
from so101 import arm_planner as planner
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory

O = DATA.parent / 'other-commands'
OPENS, OFF, FARTHER, LOW, STANDS, GRIPPED = .1, .010, .010, .008, .005, .012


def tell(arm, row, folder, source):
    """``(moments, note)``; for a failed one the wrong ones, else every first moment of being asked."""
    rec = load_trajectory(source / 'trajectories' / row['trajectory'], piles=DATA / 'piles', robots=DATA / 'robot')
    piece, goal = row['target'], np.asarray(row['goal'], float)
    with np.load(folder / 'motion' / f"{row['attempt']}.npz", allow_pickle=False) as file:
        times, joints, poses = file['time_s'], file['joint_positions_rad'].astype(float), file['body_poses_xyz_wxyz'][:, piece].astype(float)
    with np.load(folder / 'decisions' / f"{row['attempt']}.npz", allow_pickle=False) as file:
        asked, plans = file['time_s'].astype(float), file['plan_rad'].astype(float)
    cloud = planner.surface_points(rec.pile.part_bytes[piece])
    shape = lambda pose: cloud @ planner.rotation(pose[3:]).T + pose[:3]
    frames = np.minimum(np.searchsorted(times, asked - 1e-6), len(times) - 1)
    middle, low = (np.array([part(shape(pose)) for pose in poses[::3]]) for part in (lambda c: planner.box_centre(c)[:2], lambda c: c[:, 2].min() - planner.TABLE_Z))
    each = np.minimum(np.arange(len(poses)) // 3, len(middle) - 1)  # Every tenth of a second is enough.
    middle, low = middle[each], low[each]
    off = np.linalg.norm(middle - goal, axis=1)
    sites = np.array([arm.site(q) for q in joints[::3]])[each]
    later = lambda frame, seconds: min(frame + round(seconds * 30), len(times) - 1)
    found = []
    if row['command'] == 'place':
        gaps = np.array([np.linalg.norm(shape(pose) - site[:3], axis=1).min() for pose, site in zip(poses[::3], sites[::3])])[each]
        rises = np.flatnonzero((low - low[0] > .006) & (gaps < GRIPPED))
        if not len(rises):
            return [], 'the grasp fails'
        picked = int(rises[0])
        shut = joints[picked, 5]
        out = np.flatnonzero((np.arange(len(times)) > picked) & ((gaps > .02) | (joints[:, 5] > shut + OPENS)))
        lost = int(out[0]) if len(out) else len(times)
        for k, frame in enumerate(frames):
            if frame < picked + 3:
                continue
            if frame >= lost:
                if off[frame] > OFF and frame >= lost + 6:
                    found.append((asked[k], 'let go beside'))
                    break
                continue
            now, points = arm.site(joints[frame]), shape(poses[frame])
            held = (points - now[:3]) @ planner.rotation(now[3:])
            carried = [held @ planner.rotation((s := arm.site(q))[3:]).T + s[:3] for q in plans[k][::4]]
            way = np.array([np.linalg.norm(planner.box_centre(c)[:2] - goal) for c in carried])
            heights = np.array([c[:, 2].min() - planner.TABLE_Z for c in carried])
            opens = np.flatnonzero(plans[k][:, 5] > shut + OPENS)
            until = opens[0] // 4 + 1 if len(opens) else len(way)
            following = frames[k + 1] if k + 1 < len(frames) else len(times) - 1
            what = None
            if len(opens) and way[min(opens[0] // 4, len(way) - 1)] > OFF:
                what = 'opens beside'
            elif way[-1] > off[frame] + FARTHER and way[-1] > .015:
                what = 'goes wrong'
            elif (down := np.flatnonzero((heights[:until] < LOW) & (way[:until] > OFF))).size and low[frame] - heights[down[0]] > .008:
                what = 'lowers beside'
            elif lost <= following and off[min(lost, len(off) - 1)] > OFF and not len(opens):
                what = 'loses it'
            elif max(np.linalg.norm(planner.box_centre(c) - planner.box_centre(points)) for c in carried) < STANDS and np.linalg.norm(sites[later(frame, 1.)][:3] - sites[frame][:3]) < STANDS and (off[frame] > OFF or low[frame] > .008):
                what = 'stands'
            if what and not any(name != 'let go beside' for _, name in found):
                found.append((asked[k], what))
        first = next((asked[k] for k, frame in enumerate(frames) if picked + 3 <= frame < lost), None)
    else:
        top = np.array([shape(pose)[:, 2].max() for pose in poses[::3]])[each]
        blade = lambda q: (s := arm.site(q))[:3] + planner.rotation(s[3:]) @ planner.JAW_FACE
        for k, frame in enumerate(frames):
            to_go = goal - middle[frame]
            if np.linalg.norm(to_go) <= OFF:
                continue
            ahead = to_go / np.linalg.norm(to_go)
            then = frames[min(k + 2, len(frames) - 1)]
            pushed = middle[then] - middle[frame]
            hand = np.array([blade(q) for q in plans[k][::4]])
            along, across = (hand[:, :2] - middle[frame]) @ ahead, (hand[:, :2] - middle[frame]) @ [-ahead[1], ahead[0]]
            down = hand[:, 2] < top[frame]
            what = None
            if np.linalg.norm(pushed) > .005 and pushed @ ahead < .5 * np.linalg.norm(pushed):
                what = 'wrong way'
            elif down[0] and along[0] < -.004 and (past := np.flatnonzero(down & (along > .004))).size and np.linalg.norm(hand[past[0], :2] - middle[frame]) < .06 and np.linalg.norm(pushed) < .002:
                what = 'passes beside'
            elif k and np.linalg.norm(sites[later(frame, 1.)][:3] - sites[frame][:3]) < .008 and later(frame, 1.) - frame > 20:
                what = 'stands'
            if what and what not in [name for _, name in found] and ('stands' == what or not any(name != 'stands' for _, name in found)):
                found.append((asked[k], what))
        near = [k for k, frame in enumerate(frames) if np.linalg.norm(sites[frame][:2] - middle[frame]) < .06 and off[frame] > OFF]
        first = asked[near[0]] if near else asked[0]
    if row['success']:
        return ([(first, 'unselected')] if first is not None else []), None
    return sorted(found[:2]), None if found else 'no wrong moment found' if row['command'] == 'push' else f'nothing wrong while holding; lifted only at {times[picked]:.0f} s of {times[-1]:.0f}'


def main():
    returns.begin()
    arm, loop = returns.tools['arm'], O / sys.argv[1]
    folder, out = loop / 'attempts', loop / 'moments'
    out.mkdir(exist_ok=True)
    rows = [json.loads(line) for line in (folder / 'attempts.jsonl').read_text().splitlines()]
    sets, lists, counts = dict(failed={}, fair={}), [], Counter()
    seen = Counter()
    for row in rows:
        if row['command'] not in ('place', 'push') or not row.get('motion'):
            continue
        seen[row['command'], row['success']] += 1
        fair = seen[row['command'], row['success']] % 5 == 3  # In the order of play, so it stays as the file grows.
        counts[row['command'], 'succeeded' if row['success'] else 'failed'] += 1
        if row['success'] and not fair:
            continue
        try:
            moments, note = tell(arm, row, folder, DATA.parent / row['recordings'] if row.get('recordings') else DATA)
        except Exception as error:  # noqa: BLE001 - told.
            moments, note = [], f'{type(error).__name__}: {error}'
        if note == 'the grasp fails' or note and note.startswith('nothing wrong while holding'):
            lists.append(f"{row['attempt']} {row['trajectory']} {row['target']} {note}")
            note = note.split(';')[0]
        if moments:
            sets['fair' if row['success'] else 'failed'][row['attempt']] = [[round(float(t), 4), what] for t, what in moments]
        for what in [what for _, what in moments] or [note or 'nothing']:
            counts[row['command'], 'moment' if moments else 'none', what] += 1
        print(row['command'], row['attempt'], 'success' if row['success'] else 'failed', row['outcome'].get('furthest'), moments, note or '', flush=True)
    for name, moments in sets.items():
        (out / f'{name}.json').write_text(json.dumps(moments, indent=1) + '\n')
    (out / 'grasp-failed.txt').write_text('\n'.join(lists) + '\n')
    report = '\n'.join(f"{' / '.join(key)}: {n}" for key, n in sorted(counts.items()))
    (out / 'report.txt').write_text(report + '\n')
    print(report)


if __name__ == '__main__':
    main()
