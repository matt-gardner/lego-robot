"""Look first, then turn: can the hand bring the told piece into the wrist picture knowing only its direction, and has it room to turn afterwards?

usage: look_first.py DATA AUDIT_DIR OUT.jsonl [--count 200] [--gone LIST ...] [--processes 5] [--table]      (goes on where it stopped)

Starts of ordinary grasp recordings, the arm at home, nothing moved. The wrist roll stays as at home ("not turned for it"); the hand points down; its height over the table is one of HEIGHTS.
Aim      The hand goes where the piece would be in the middle of the picture if it were where its direction says. The direction is told anew all the time and is always off by the same angle ERRORS, to one of 8 sides, so what
         counts is the distance of the camera at the looking pose: 6 degrees are 10 mm at 100 mm. (Off by 6 degrees only at the start and never corrected would be three times as much; not studied.)
Pose     Of the poses at one height that put the aimed point in the middle third of the picture the one nearest to the middle; it must be in reach, and the way from home free of pieces, walls and the arm itself,
         either straight or over a point 60 mm higher.
In view  N = 50, 150, 400 visible pixels of the policy's 320x240 picture; "complete": 90% of the outline inside and half of it visible.
Room     From the looking pose to 50 mm (or 40, 30, 20) above the recorded grasp, turned as recorded or half a turn round, whichever turns the wrist less, and down: free of pieces, walls and the arm itself, in reach.
         A stand-in for the planner: another grasp of the same piece might do where this one does not.
A start counts at an error if it works to ALL 8 sides; the mean over the sides is given too.
"""
import argparse
import json
import math
import multiprocessing
from pathlib import Path
import traceback

import place_error
import numpy as np
from scipy.spatial import cKDTree

from in_picture import BOXES, View, is_in
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

HEIGHTS = (.05, .06, .07, .08, .09, .10)
ERRORS = (0, 3, 6)
BACK, SIDE = np.arange(-.02, .101, .01), (-.02, 0., .02)


def with_roll(arm, position, roll, seed):
    """Joints that hold the hand upright at ``position`` with the wrist roll at ``roll``."""
    heading = math.atan2(position[1], position[0])
    for _ in range(4):
        q = arm.ik(position, heading, seed)
        if q is None:
            return None
        off = (q[4] - roll + math.pi) % (2 * math.pi) - math.pi
        if abs(off) < .02:
            return q
        trial = arm.ik(position, heading + .1, np.r_[q, seed[5]])
        if trial is None:
            return None
        slope = ((trial[4] - q[4] + math.pi) % (2 * math.pi) - math.pi) / .1
        if abs(slope) < .3:
            return None
        heading -= off / slope
    return None


def study(job):
    arm = place_error.ARM
    recording = load_trajectory(Path(job['folder']), piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
    target, phases = recording.command['target_index'], recording['tick_phase']
    begin, close = int(np.flatnonzero(phases == 'approach')[0]), int(np.flatnonzero(phases == 'close')[0])
    k = int(np.searchsorted(recording.observation_ticks, begin, side='right')) - 1
    home, poses = recording['joint_positions_rad'][k].astype(float), recording['body_poses_xyz_wxyz'][k].astype(float)
    grasp = recording['tick_joint_positions_rad'][close].astype(float)
    scene = planner.Scene(recording.pile.part_bytes, poses, recording.static_boxes)
    cloud, others = scene.clouds[target], scene.others(target)
    everything, rest = cKDTree(np.vstack([others, cloud])), cKDTree(others)
    centre = (cloud.min(0) + cloud.max(0)) / 2
    view = View(arm, scene, target)
    fovy = float(view.model.cam_fovy[view.camera])
    spans = [np.ptp(cloud[:, :2] @ [math.cos(a), math.sin(a)]) for a in np.arange(0, math.pi, math.pi / 36)]
    out = np.array([*(centre[:2] / np.linalg.norm(centre[:2])), 0.])
    left = np.array([-out[1], out[0], 0.])
    site = arm.site(grasp)
    upright = planner.rotation(site[3:])
    ends = []
    for half in (0., math.pi):
        turn = upright @ planner.rotation([math.cos(half / 2), 0., 0., math.sin(half / 2)])
        for up in (.05, .04, .03, .02):
            heading = math.atan2(turn[1, 0], turn[0, 0])
            q = arm.ik(site[:3] + upright[:, 2] * up, heading, home)
            at = None if q is None else arm.ik(site[:3], heading, np.r_[q, home[5]])
            if at is not None:
                ends.append((np.r_[q, grasp[5]], np.r_[at, grasp[5]]))
                break
    poses_at = {}

    def pose_for(height, aim):
        """The looking pose that puts ``aim`` in the middle, and why there is none."""
        key = height, *np.round(aim, 4)
        if key in poses_at:
            return poses_at[key]
        found = []
        for back in BACK:
            for side in SIDE:
                spot = np.r_[(aim - out * back + left * side)[:2], planner.TABLE_Z + height]
                q = with_roll(arm, spot, home[4], home)
                if q is None:
                    continue
                q = np.r_[q, home[5]]
                seen = planner.image_position(arm.site(q, 'wrist_cam'), aim, fovy)
                if seen and max(abs(seen[0] - .5), abs(seen[1] - .5)) < 1 / 6:
                    found.append((math.hypot(seen[0] - .5, (seen[1] - .5) * .75), seen[2], q))
        result = 'out of reach', None
        for _, away, q in sorted(found, key=lambda pose: pose[0])[:6]:
            result = ('way not free', None) if result[1] is None else result
            raised = arm.ik(arm.site(q)[:3] + [0, 0, .06], math.atan2(planner.rotation(arm.site(q)[3:])[1, 0], planner.rotation(arm.site(q)[3:])[0, 0]), q)
            ways = [[home, q], *([] if raised is None else [[home, np.r_[raised, home[5]], q]])]
            if any(arm.clear(way, everything) and arm.passes_itself(way) for way in ways):
                result = 'fine', (q, away)
                break
        poses_at[key] = result
        return result

    rows = []
    for height in HEIGHTS:
        first = pose_for(height, centre)
        if first[1] is None:
            rows.append(dict(height=height, why=first[0]))
            continue
        q, away = first[1]
        room = []
        for above, at in ends:
            way = [q, np.r_[above[:5], q[5]], above]
            if arm.clear(way, rest) and arm.clear([above, at], rest, touch=True) and arm.passes_itself([q, above, at]):
                room.append(float(np.degrees(abs(above[4] - q[4]))))
        cam, sides = arm.site(q, 'wrist_cam'), {}
        for error in ERRORS:
            tries = []
            axis = (centre - cam[:3]) / np.linalg.norm(centre - cam[:3])
            across = np.linalg.svd(axis[None])[2][1:]
            for i in range(8 if error else 1):
                shift = away * math.tan(math.radians(error)) * (math.cos(i * math.pi / 4) * across[0] + math.sin(i * math.pi / 4) * across[1])
                why, pose = pose_for(height, centre + shift)
                tries.append(dict(why=why) if pose is None else dict(view.look(pose[0], poses), why=why))
            sides[error] = tries
        hand = arm.site(q)
        rows.append(dict(height=height, why='fine', away=away * 1e3, level=float(np.linalg.norm(hand[:2] - centre[:2]) * 1e3), room=min(room) if room else None, sides=sides))
    return dict(folder=Path(job['folder']).name, pile=recording.doc['pile_id'], long=float(max(spans) * 1e3), pieces=len(scene.clouds), wrist_turn=float(np.degrees(grasp[4] - home[4])), rows=rows)


def aside(job):
    """``study`` in a copy of this process, as every camera model leaves memory behind."""
    import os
    read, write = os.pipe()
    child = os.fork()
    if not child:
        try:
            os.close(read)
            with os.fdopen(write, 'w') as file:
                try:
                    json.dump(study(job), file)
                except Exception:
                    json.dump(dict(folder=Path(job['folder']).name, error=traceback.format_exc()[-400:]), file)
        finally:
            os._exit(0)
    os.close(write)
    with os.fdopen(read) as file:
        text = file.read()
    os.waitpid(child, 0)
    return json.loads(text) if text else dict(folder=Path(job['folder']).name, error='died')


def table(rows):
    print(len(rows), 'starts;', sum('error' in row for row in rows), 'errors', next((row['error'] for row in rows if 'error' in row), ''))
    rows = [row for row in rows if 'error' not in row]
    size = lambda row: 'small' if row['long'] < 20 else 'medium' if row['long'] < 40 else 'large'
    tests = {**{str(n): (lambda at, n=n: at.get('visible', 0) >= 4 * n) for n in BOXES.values()}, 'complete': lambda at: 'whole' in at and is_in(at)}

    def works(row, height, error, test):
        at = next(r for r in row['rows'] if r['height'] == height)
        return at['why'] == 'fine' and all(test(side) for side in (at['sides'].get(str(error)) or at['sides'].get(error)))

    for words, chosen in (('all', rows), *((s, [row for row in rows if size(row) == s]) for s in ('small', 'medium', 'large')), ('loose, up to 40 pieces', [row for row in rows if row['pieces'] <= 40]), ('heaps, over 40 pieces', [row for row in rows if row['pieces'] > 40])):
        if len(chosen) < 10:
            continue
        print(f'\n== {words}: {len(chosen)} starts')
        for height in HEIGHTS:
            at = [next(r for r in row['rows'] if r['height'] == height) for row in chosen]
            fine = [r for r in at if r['why'] == 'fine']
            line = f'  {height * 1e3:.0f} mm high: pose {len(fine) / len(chosen):4.0%} (out of reach {np.mean([r["why"] == "out of reach" for r in at]):.0%}, way not free {np.mean([r["why"] == "way not free" for r in at]):.0%})'
            for error in ERRORS:
                line += f' | off {error}: ' + ' '.join(f'{np.mean([works(row, height, error, test) for row in chosen]):4.0%}' for test in tests.values())
            both = np.mean([works(row, height, 6, tests['150']) and r['room'] is not None for row, r in zip(chosen, at)])
            line += f" | then room to turn {np.mean([r['room'] is not None for r in fine]) if fine else 0:4.0%}, wrist {np.percentile([r['room'] for r in fine if r['room'] is not None] or [0], [50, 90]).round().astype(int).tolist()} deg | N=150 at 6 deg and room {both:4.0%} | camera {np.median([r['away'] for r in fine]) if fine else 0:.0f} mm away, hand {np.median([r['level'] for r in fine]) if fine else 0:.0f} mm aside"
            print(line)
        for error in ERRORS:
            line = f'  at ANY of these heights, off {error}: '
            for name, test in tests.items():
                seen = [any(works(row, h, error, test) for h in HEIGHTS) for row in chosen]
                room = [any(works(row, r['height'], error, test) and r.get('room') is not None for r in row['rows']) for row in chosen]
                line += f'{name} {np.mean(seen):.0%}, with room to turn {np.mean(room):.0%};  '
            print(line)
    print('\n(columns after "off": N = 50, 150, 400, complete; to all 8 sides)')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--gone', type=Path, nargs='*', default=[])
    parser.add_argument('--processes', type=int, default=5)
    parser.add_argument('--table', action='store_true')
    args = parser.parse_args()
    if not args.table:
        gone = {line.split('/')[-1] for path in args.gone for line in path.read_text().split()}
        jobs = [job for job in json.loads((args.folder / 'ordinary.json').read_text()) if Path(job['folder']).name not in gone]
        jobs = [jobs[k] for k in np.random.default_rng(31).permutation(len(jobs))[:args.count]]
        done = {json.loads(line)['folder'] for line in args.out.read_text().splitlines()} if args.out.exists() else set()
        jobs = [job for job in jobs if Path(job['folder']).name not in done]
        with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (args.data,)) as pool, args.out.open('a') as file:
            for row in pool.imap_unordered(aside, jobs, chunksize=1):
                file.write(json.dumps(row) + '\n')
                file.flush()
    table([json.loads(line) for line in args.out.read_text().splitlines()])


if __name__ == '__main__':
    main()
