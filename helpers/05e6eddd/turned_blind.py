"""Which grasp answers of a training collection turn the wrist before the told piece is in the wrist picture, and from which frame on it is.

usage: turned_blind.py jobs LISTS_DIR JOBS.json COLLECTION.json [COLLECTION.json ...]      reads the big collections, one after the other, and ends
       turned_blind.py heldout DATA REPLANNED JOBS.json COLLECTION.json                    the same for grasps that only serve evaluation
       turned_blind.py run DATA JOBS.json OUT.jsonl [--processes 1]                        goes on where it stopped; never opens a collection
       turned_blind.py lists JOBS.json OUT.jsonl OUT_DIR

Every recording of the collections with the command grasp that has a training segment. LISTS_DIR has the folders (corrections-final.json, ordinary.json).
turn     of the wrist roll joint, from the first learned frame (corrections: the decision; ordinary: the beginning of the approach) until the jaws begin to close
visible  so many pixels of the 320x240 picture, by a ray every 4 pixels of 640x480 on the collision shapes: a ray counts 4 pixels, so 30 is 8 rays. Pieces and fingers hide what is behind them.
frame    number of the camera frame in the recording, as in the collection's segments. Looked at every 6th, then back one by one.
BLIND    a turn of at least 15 degrees, over half of it done before the first frame with 150 visible pixels, or never so many before the jaws close. ``blind30``: the same with 30 pixels.
"""
import argparse
from collections import Counter
import json
import multiprocessing
from pathlib import Path
import traceback

import place_error
import numpy as np

from in_picture import SOME, TARGET, View
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

LEAST, STEP, TURN = (30, 150), 6, 15.


def study(job):
    recording = load_trajectory(Path(job['folder']), piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
    entry, target, phases, ticks = recording.doc.get('correction'), recording.command['target_index'], recording['tick_phase'], recording.observation_ticks
    begin = entry['decision_tick'] if entry else int(np.flatnonzero(phases == 'approach')[0])
    first = int(np.searchsorted(ticks, begin, side='right')) - 1
    shut = np.flatnonzero(phases[begin:] == 'close')
    if not len(shut):
        return dict(start=first, closes=None)
    close = begin + int(shut[0])
    last = int(np.searchsorted(ticks, close, side='right')) - 1
    poses, joints = recording['body_poses_xyz_wxyz'].astype(float), recording['joint_positions_rad'].astype(float)
    try:
        roll = np.degrees(recording['tick_joint_positions_rad'][:, 4].astype(float))
    except KeyError:  # Old recordings have the joints at camera frames only.
        roll = np.interp(np.arange(len(phases) + 1), ticks, np.degrees(joints[:, 4]))
    scene = planner.Scene(recording.pile.part_bytes, poses[first], recording.static_boxes)

    def ask(_):
        view, known = View(place_error.ARM, scene, target), {}

        def visible(k):
            if k not in known:
                view.data.qpos[view.joints] = joints[k]
                view.data.mocap_pos[view.mocap], view.data.mocap_quat[view.mocap] = poses[k][:, :3], poses[k][:, 3:]
                view.mj.mj_fwdPosition(view.model, view.data)
                rays = view.rays[view.cast(view.rays, [0, 0, 0, 0, 0, 1]) >= 0]
                known[k] = 4 * int((view.model.geom_group[view.cast(rays, SOME)] == TARGET).sum()) if len(rays) else 0
            return known[k]
        found = {}
        for k in [*range(first, last, STEP), last]:
            for least in LEAST:
                if str(least) not in found and visible(k) >= least:
                    while k - 1 >= first and visible(k - 1) >= least:
                        k -= 1
                    found[str(least)] = k
            if len(found) == len(LEAST):
                break
        return json.dumps(found)
    planner_view = planner.WristView
    try:
        planner.WristView = lambda *_: None  # The own view is built in the short-lived copy instead.
        found = json.loads(planner.WristViewAside(place_error.ARM, scene).answer(ask))
    finally:
        planner.WristView = planner_view
    total = float(roll[close] - roll[begin])
    row = dict(start=first, closes=last, turn=total)
    for least in LEAST:
        k = found.get(str(least))
        done = None if k is None else float(roll[max(begin, int(ticks[k]))] - roll[begin])
        row.update({f'seen{least}': k, f'done{least}': done, f'blind{least}': bool(abs(total) >= TURN and (k is None or total * done > .5 * total ** 2))})
    return row


def one(job):
    try:
        return dict(job, **study(job))
    except Exception:
        return dict(job, error=traceback.format_exc()[-300:])


def population(folder, collections):
    where, jobs = {}, []
    for name in ('corrections-final', 'ordinary'):
        for row in json.loads((folder / f'{name}.json').read_text()):
            where[Path(row['folder']).name] = row
    for path in collections:
        doc = json.loads(path.read_text())
        training = {doc['segments'][name]['trajectory'] for name in doc['train_segments']}
        grasps = {name: row for name, row in doc['recordings'].items() if row['command'] == 'grasp'}
        chosen = {name: row for name, row in grasps.items() if row['trajectory'] in training}
        missing = [name for name, row in chosen.items() if row['trajectory'].split('/')[-1] not in where]
        print(f'{path.parent.name[:12]}: {len(doc["recordings"])} recordings, {len(grasps)} grasps, {len(chosen)} of them in training; folder unknown: {len(missing)}', missing[:3], flush=True)
        jobs += [dict(id=name, store=path.parent.name[:12], set=where[key]['set'], folder=where[key]['folder']) for name, row in sorted(chosen.items()) if (key := row['trajectory'].split('/')[-1]) in where]
    return jobs


def heldout(data, again, path):
    """The grasps of a collection that only serve evaluation, and those of ``again``, a folder of recordings."""
    doc, jobs = json.loads(path.read_text()), []
    training = {doc['segments'][name]['trajectory'] for name in doc['train_segments']}
    for name, row in sorted(doc['recordings'].items()):
        if row['command'] == 'grasp' and row['trajectory'] not in training:
            jobs.append(dict(id=name, store=path.parent.name[:12] + '-heldout', set='ordinary, held out', folder=str(data / 'trajectories' / row['trajectory'])))
    for file in sorted((again / 'trajectories').glob('*/*/trajectory.json')):
        jobs.append(dict(id=json.loads(file.read_text())['recording_id'], store=again.name, set='held out, planned again', folder=str(file.parent)))
    print(Counter(job['store'] for job in jobs), 'folder missing:', [job['folder'] for job in jobs if not Path(job['folder']).is_dir()])
    return jobs


def lists(rows, jobs, out):
    out.mkdir(parents=True, exist_ok=True)
    known = {row['id']: row for row in rows}
    print('asked', len(jobs), 'known', sum(job['id'] in known for job in jobs), 'errors', sum('error' in row for row in known.values()))
    for store in sorted({job['store'] for job in jobs}):
        some = [known[job['id']] for job in jobs if job['store'] == store and job['id'] in known and 'error' not in known[job['id']]]
        blind = [row for row in some if row.get('blind150')]
        (out / f'blind-{store}.txt').write_text(''.join(row['id'] + '\n' for row in blind))
        (out / f'frames-{store}.json').write_text(json.dumps({row['id']: dict(blind=bool(row.get('blind150')), seen=row.get('seen150'), **{key: row.get(key) for key in ('start', 'closes', 'seen30', 'blind30', 'turn', 'done150', 'done30')}) for row in some}, indent=0))
        early = lambda chosen, key: sum((row[key] if row[key] is not None else row['closes']) - row['start'] for row in chosen)
        turning = [row for row in some if row['closes'] is not None and abs(row['turn']) >= TURN]
        print(f'\n{store}: {len(some)} grasps, {len(turning)} turn {TURN:.0f} deg or more; BLIND {len(blind)} ({len(blind) / len(some):.1%}), with 30 pixels {sum(bool(row.get("blind30")) for row in some)}; '
              f'never 150 pixels before the closing: {sum(row["seen150"] is None for row in blind)} of the blind; the jaws hold it already: {sum(row["closes"] is None for row in some)}')
        if blind:
            print(f'  frames of the blind ones before the piece is seen: {early(blind, "seen150")} (150), {early(blind, "seen30")} (30), of {sum(row["closes"] - row["start"] for row in blind)} from the start to the closing; '
                  f'first frame after the start, 10/50/90%: {np.percentile([(row["seen150"] if row["seen150"] is not None else row["closes"]) - row["start"] for row in blind], [10, 50, 90]).round().tolist()}')
        every, bad = Counter(row['set'] for row in some), Counter(row['set'] for row in blind)
        for name, count in sorted(every.items()):
            print(f'  {name:<52} {bad[name]:>5} of {count:>5}  {bad[name] / count:4.0%}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('what', choices=('jobs', 'heldout', 'run', 'lists'))
    parser.add_argument('paths', type=Path, nargs='+')
    parser.add_argument('--processes', type=int, default=1)
    parser.add_argument('--most', type=int, help='only so many, to try it')
    args = parser.parse_args()
    if args.what == 'jobs':
        folder, out, *collections = args.paths
        out.write_text(json.dumps([job for path in collections for job in population(folder, [path])]))
        return
    if args.what == 'heldout':
        data, again, out, collection = args.paths
        out.write_text(json.dumps(heldout(data, again, collection)))
        return
    read = lambda path: [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    if args.what == 'lists':
        jobs, rows, out = args.paths
        return lists(read(rows), json.loads(jobs.read_text()), out)
    data, jobs, out = args.paths
    done = {row['id'] for row in read(out) if 'error' not in row}  # Failed ones are done again; the later row counts.
    left = [job for job in json.loads(jobs.read_text()) if job['id'] not in done]
    left = [left[k] for k in np.random.default_rng(5).permutation(len(left))[:args.most]]
    print(len(left), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (data,), maxtasksperchild=100) as pool, out.open('a') as file:
        for row in pool.imap_unordered(one, left, chunksize=2):
            file.write(json.dumps(row) + '\n')
            file.flush()


if __name__ == '__main__':
    main()
