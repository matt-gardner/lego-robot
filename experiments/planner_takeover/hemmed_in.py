"""Which of the planner's own limits keeps a hemmed-in piece from being grasped? Geometry only: nothing is moved.

usage: hemmed_in.py DATA MADE OUT.jsonl [--processes 12]     goes on where it stopped

MADE is a folder of new_starts.py: its ``states`` name pieces of training piles for which the planner found no grasp from rest, and why. Each piece is asked
again from the same start, first with ever deeper shoving, then with one limit after the other loosened on top of the deepest, then with all of them.
A line a piece: ``before`` what new_starts.py said, and for every setting None if there is a way to a grasp, or why not.
"""
import argparse
import contextlib
import json
import math
import multiprocessing
from pathlib import Path
import time
import types

import turn_data  # First: sets thread counts before numpy.
import numpy as np

import new_starts
from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping
from so101.trajectory_data import load_trajectory

DEEP = .015
SHOVES = .002, .006, .008, .010, .012, .015
FINE = tuple(math.radians(d) for d in (0, -7.5, 7.5, -15, 15, -22.5, 22.5, -30, 30, -37.5, -45, -52.5, -60, 37.5, 45))
TWISTED = tuple(math.radians(d) for d in (0, 15, -15, 30, -30))
LIMITS = {
    'camera': dict(camera=True),  # The camera may pass through other pieces.
    'soft way': dict(soft=1.),  # The fingers may brush on the whole way, not only over its last 3 cm.
    'leans': dict(pitches=FINE),
    'twist': dict(twists=TWISTED),
    'jaws': dict(openings=(.15, .08, .05, .03)),
    'slope': dict(slope=math.tan(math.radians(40))),
    'width': dict(width=.026),
    'shallow': dict(contact=.0015),
    'deeper shove': dict(by=.025),
}


def firmness(cloud, option):
    """How likely a grasp is to lift the piece, as a sum to compare (hemmed_grip.py: fitted on 63 grasps that lifted and 43 that squeezed the piece out; of two on other piles it is right about 77% of the time).

    More of the pads' height on the piece is better, steep sides and a far-off middle are worse.
    """
    _, site, turn, *_ = option
    local = (cloud - site) @ turn
    middle = planner.box_centre(local)
    between = local[(np.abs(local[:, 1]) <= .006) & (local[:, 2] > -planner.PAD_BELOW - .0005) & (local[:, 2] < planner.PAD_ABOVE + .0005)]
    pad = float(np.ptp(between[:, 2])) if len(between) else 0.
    steep = 45.
    if pad > .002:
        levels = [(z, level.min(), level.max()) for z in np.arange(between[:, 2].min(), between[:, 2].max(), .001) if len(level := between[np.abs(between[:, 2] - z) <= .0011][:, 0]) >= 2]
        if len(levels) > 2:
            z, left, right = np.array(levels).T
            steep = max(abs(math.degrees(math.atan(np.polyfit(z, edge, 1)[0]))) for edge in (left, right))
    return 1.75 * min(pad, .0105) / .0105 - 1.59 * steep / 45 - 1.53 * min(abs(middle[1]), .05) / .05


def firmest_first(arm, scene, target, toward, usual=grasping.recorded_grasps):
    seed, options = usual(arm, scene, target, toward)
    here = np.asarray(toward, float)[3:]
    return seed, sorted(options, key=lambda option: (-round(firmness(scene.clouds[target], option), 1), grasping.turn_between(grasping.quaternion(option[2]), here)))  # Equally firm both ways round: the smaller turn.


@contextlib.contextmanager
def loosened(going, by, camera=False, soft=None, pitches=None, twists=None, openings=None, slope=None, width=None, contact=None, firm=False, raised=()):
    """The planner with these limits for as long as the block lasts. ``firm``: the firmest grasp first instead of the one nearest the piece's middle."""
    arm = going.arm
    changes = [(grasping, 'SOFT', soft), (planner, 'PITCHES', pitches), (grasping, 'TWISTS', twists), (planner, 'OPENINGS', None if openings is None else np.array(openings)), (planner, 'MAX_GRASP_WIDTH', width),
               (planner, 'MIN_PAD_CONTACT', contact), (grasping, 'recorded_grasps', firmest_first if firm else None)]
    before = [(where, name, getattr(where, name)) for where, name, value in changes if value is not None]
    for where, name, value in changes:
        if value is not None:
            setattr(where, name, value)
    arm.shover = arm.shoving(by, raised=raised) if by > planner.TOUCH or raised else None
    if slope is not None:
        arm.shover.slope = slope
    if camera:
        arm.camera_clear = lambda *_: True
    try:
        yield
    finally:
        for where, name, value in before:
            setattr(where, name, value)
        arm.shover = None
        arm.__dict__.pop('camera_clear', None)


def refused(going, **limits):
    with loosened(going, **limits):
        try:
            going.choose_recorded()
        except planner.NoPlan as error:
            return str(error)
    return None


def study(job):
    args, pile, row = job
    began, found = time.time(), dict(pile=pile, target=row['target'], before=row['result'])
    try:
        arm, data = new_starts.begin(args.data), args.data
        folder, _ = new_starts.recording_of(data, pile)
        _, trial = new_starts.at_start(arm, load_trajectory(folder), row['target'])
        q = np.asarray(trial.demo.recorder.q[-1], float)
        going = grasping.Continuation(trial, arm.site(q))
        going.look()
        scene = trial.demo.scene
        size = np.ptp(scene.clouds[row['target']], axis=0)
        found.update(pieces=len(scene.clouds), size_mm=(size * 1e3).round(1).tolist(), top_mm=float(scene.clouds[row['target']][:, 2].max() * 1e3))
        for by in SHOVES:
            found[f'{by * 1e3:.0f} mm'] = why = refused(going, by=by)
            if why is None:
                break
        else:
            for name, limits in LIMITS.items():
                found[name] = refused(going, **{'by': DEEP, **limits})
            found['all'] = refused(going, **{key: value for limits in LIMITS.values() for key, value in limits.items()})
    except Exception as error:
        found['error'] = f'{type(error).__name__}: {error}'[:300]
    return dict(found, seconds=round(time.time() - began, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('made', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--processes', type=int, default=12)
    parser.add_argument('--count', type=int)
    args = parser.parse_args()
    done = {(row['pile'], row['target']) for row in map(json.loads, args.out.read_text().splitlines())} if args.out.exists() else set()
    jobs = [(types.SimpleNamespace(data=args.data), path.stem, row) for path in sorted((args.made / 'states').glob('*.json')) for row in json.loads(path.read_text())['rows'] if 'target' in row and row['result'] != 'works']
    jobs = [job for job in jobs if (job[1], job[2]['target']) not in done][:args.count]
    print(len(jobs), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=8) as pool, args.out.open('a') as out:
        for row in pool.imap_unordered(study, jobs, chunksize=1):
            print(json.dumps(row), file=out, flush=True)


if __name__ == '__main__':
    main()
