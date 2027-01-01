"""The coordinator's questions about the last 30 mm of a place (Dec 27). usage: last_way.py SET      One process, files only.
1. Windows per step that begin with the piece in hand before letting go, by the way still to go across the table (piece's body to where it lies in the end), winner's data.
2. Is the goal in the wrist picture there, how far is the camera, what is a degree worth; for recordings and for the model's own attempts, and there also: does the told box of the held piece cover the goal's?"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

W, DATA = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data'
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
import numpy as np

from so101.control_model import seen_command as s
from so101.control_model.rolling_resident import Snapshot
from so101.control_model.seen_scene import wrist_rig
from so101.corrections import CorrectionWindows
from so101.sft_view import current
from so101.trajectory_data import load_trajectory

rig, rng = wrist_rig(), np.random.default_rng(0)
BANDS = ('there, under 5 mm', '5-15 mm', '15-30 mm', 'over 30 mm')
band = lambda mm: BANDS[int(np.searchsorted([5, 15, 30], mm, side='right'))]


def sight(link, goal):
    """Of a goal on the table (its height told too): in the picture? distance from the camera in mm; mm on the table for a degree across the view and along it."""
    origin, axes = s.camera_frame(link, rig)
    p = (goal - origin) @ axes
    far = np.linalg.norm(p)
    inside = p[2] > .001 and abs(p[0] / p[2] * s.FOCAL) < s.WIDTH / 2 and abs(p[1] / p[2] * s.FOCAL) < s.HEIGHT / 2
    steep = abs(goal[2] - origin[2]) / far
    return inside, far * 1e3, far * 1e3 * np.radians(1), far * 1e3 * np.radians(1) / max(steep, .05), (origin[2] - goal[2]) * 1e3


cache = {}


def carry(path):
    """Of one place: frame of the grasp's lift, frame of letting go, way to go per frame, links, goal."""
    if path not in cache:
        t = load_trajectory(path)
        phase, ticks = np.asarray(t['tick_phase']).astype(str), np.asarray(t.observation_ticks)
        at = lambda name, other: int(np.searchsorted(ticks, np.flatnonzero(phase == name)[0])) if (phase == name).any() else other
        body = np.array(t['body_poses_xyz_wxyz'])[:, t.command['target_index'], :3]
        # Without a lift it begins with the piece in hand; its first frame of carrying counts then.
        cache[path] = at('lift', min(at('transport', len(ticks)), at('place', len(ticks)))), at('release', 0), np.linalg.norm(body[:, :2] - body[-1, :2], axis=1) * 1e3, np.array(t['arm_poses_xyz_wxyz'])[:, rig['link']], np.array([*t.command['goal_xy'], 0.])
    return cache[path]


def tell(title, some, scale):
    count = Counter(b for b, *_ in some)
    print(title)
    for b in BANDS:
        rows = np.array([r[1:] for r in some if r[0] == b], float)
        if len(rows):
            print(f'   {b:18} {count[b] * scale:6.2f} windows per step | letting go begins within the window {np.mean(rows[:, 5]):4.0%} | goal in the picture {np.mean(rows[:, 0]):4.0%} | camera {np.median(rows[:, 1]):.0f} mm from it, {np.median(rows[:, 4]):.0f} above | one degree: {np.median(rows[:, 2]):.1f} mm across, {np.median(rows[:, 3]):.1f} along')


store = DATA / 'sft-audited-20261226'
r = json.loads((store / 'revisions' / current(store) / 'collection.json').read_text())
places = {row['trajectory'] for row in r['recordings'].values() if row['command'] == 'place'}
every, keys = sum(len(r['segments'][k]['offsets']) for k in r['train_segments']), [k for k in r['train_segments'] if r['segments'][k]['trajectory'] in places]
some, share = [], 500 / len(keys)
for i in rng.permutation(len(keys))[:500]:
    spec = r['segments'][keys[i]]
    lift, release, way, links, goal = carry(DATA / 'trajectories' / spec['trajectory'])
    some += [(band(way[f]), *sight(links[f], goal), release - f <= 50) for o in spec['offsets'] if lift <= (f := spec['range'][0] + o) < release]
tell('1. ordinary, 32 windows a step', some, 32 / every / min(share, 1))

store = DATA / 'corrections/round-4-B-without-faulty/sft'
snap, some, steps = Snapshot(store), [], 400
windows = CorrectionWindows(snap, seed=61000, at_decision=.8, groups=2, closing=.5, turned=0, newest=.5)
for _ in range(steps):
    for key in windows.draw(16):
        if windows.command[key] == 'place':
            rid, f = snap.segments[snap.data[key][2]][0]['recording_id'], int(key.rsplit(':', 1)[1])
            lift, release, way, links, goal = carry(store.parent / 'trajectories' / snap.view.report['recordings'][rid]['trajectory'])
            if lift <= f < release:
                some.append((band(way[f]), *sight(links[f], goal), release - f <= 50))
tell('   corrections, 16 windows a step', some, 1 / steps)

name = sys.argv[1]
why = {f['start']: f for f in json.loads((W / f'where-place-{name}.json').read_text())}
some, covered, inside, told_off, held, off_hand = [], [], [], [], [], []
for row in map(json.loads, open(W / 'validation' / name / 'attempts.jsonl')):
    if row['command'] != 'place' or why[row['start']]['why'].startswith('grasp'):
        continue
    d = np.load(W / 'validation' / name / 'decisions' / f"{row['attempt']}.npz")
    m = np.load(W / 'validation' / name / 'motion' / f"{row['attempt']}.npz")
    if not some:
        print('   (a decision file holds', {k: d[k].shape for k in d.files}, ')')
    goal, ticks = np.array([*row['goal'], -.003]), np.rint(m['time_s'] / .002).astype(int)
    body, links = m['body_poses_xyz_wxyz'][:, row['target'], :3], m['arm_poses_xyz_wxyz'][:, rig['link']]
    for k, second in enumerate(d['time_s']):
        i = int(abs(m['time_s'] - second).argmin())
        mm = np.linalg.norm(body[i, :2] - goal[:2]) * 1e3
        apart = np.linalg.norm(s.between_jaws(links[i], rig) - body[i])
        if body[i, 2] - body[0, 2] < .005 and mm > 30 or apart > .06:
            continue
        some.append((band(mm), *sight(links[i], goal), False))
        roles = list(map(str, d['roles'][k]))
        piece, spot = d['entity_box'][k][roles.index('object')], d['entity_box'][k][roles.index('destination')]
        # The told direction against the true one from where the camera is: how good is the input itself?
        origin, axes = s.camera_frame(links[i], rig)
        true = (goal - origin) @ axes
        if mm <= 30:
            told_off.append(np.degrees(np.arccos(np.clip(spot[:3] @ true / np.linalg.norm(true) / np.linalg.norm(spot[:3]), -1, 1))))
            held.append(np.allclose(piece[:3], s.IN_HAND / np.linalg.norm(s.IN_HAND), atol=1e-3))
            off_hand.append(np.linalg.norm((body[i] - s.between_jaws(links[i], rig))[:2]) * 1e3)
        if mm <= 30:
            inside.append(spot[7] > 0)
            if spot[7] > 0 and piece[7] > 0:
                covered.append(abs(spot[3] - piece[3]) < piece[5] / 2 and abs(spot[4] - piece[4]) < piece[6] / 2)
tell("2. the model's own places with the piece in hand (counts, not per step)", some, 1)
print(f'   told direction of the goal off by, degrees: median {np.median(told_off):.2f}, most {np.max(told_off):.2f} | piece told as "between the jaws" in {np.mean(held):.0%}; its body really lies beside that point by, mm: 25, 50, 75, 90 of 100', np.percentile(off_hand, [25, 50, 75, 90]).round(1).tolist())
print(f'   within 30 mm: goal box told in {np.mean(inside):.0%} of {len(inside)} decisions; of those with both boxes its middle lies inside the held piece\'s box in {np.mean(covered):.0%} of {len(covered)}')
