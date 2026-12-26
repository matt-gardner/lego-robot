"""Can the picture tell look-alike starts with different grasps apart? usage: audit_twins.py DATA AUDIT_DIR [--pilot PILOT_DIR] --out OUT.json [--pairs 400] [--processes 5]

Ordinary grasp recordings. Look-alike as in audit_table.py: arm, history, last order, direction and apparent size of the piece. Moments of the same two recordings are one pair, at the look-alike moment farthest from
the closing, because that is where the turn is chosen. No filter by the true lie of the piece. For up to --pairs random pairs that differ, and as many that agree:
in view    the told piece shows at least 20 pixels in both wrist pictures, in one or in none (planner's view: pieces hide each other, fingers hide nothing)
overlap    outlines of the two pieces seen from above, each placed as its own hand sees it: common area over joined area. SAME LIE if at least .7
told apart SAME LIE and answers differ: neither picture nor numbers give a reason in the piece itself. Neighbours can still be one: ``neighbours`` is the same overlap for everything within 60 mm.
"""
import argparse
from collections import Counter, defaultdict
import json
import multiprocessing
from pathlib import Path

import place_error
import cv2
import numpy as np
from scipy.spatial import cKDTree

from audit_table import differ, numbers
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

SEEN, SAME, CELL = 20, .7, 1.


def drawn(clouds, middle, base):
    """Top view of the outlines, 1 mm a cell, 160 mm wide round ``middle``, turned so that the direction from the base points up."""
    c, s = np.cos(-base), np.sin(-base)
    picture = np.zeros((160, 160), np.uint8)
    for cloud in clouds:
        flat = (cloud[:, :2] - middle) @ np.array([[c, s], [-s, c]]) * 1e3 / CELL + 80
        hull = cv2.convexHull(flat.astype(np.float32)).round().astype(np.int32)
        cv2.fillConvexPoly(picture, hull, 1)
    return picture.astype(bool)


def look(job):
    try:
        folder, tick = job
        recording = load_trajectory(Path(folder), piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
        k = int(np.searchsorted(recording.observation_ticks, tick, side='right')) - 1
        scene = planner.Scene(recording.pile.part_bytes, recording['body_poses_xyz_wxyz'][k].astype(float), recording.static_boxes)
        joints, target = recording['joint_positions_rad'][k].astype(float), recording.command['target_index']
        pixels = planner.WristViewAside(place_error.ARM, scene).seen(joints, scene.poses)[target]
        cloud = scene.clouds[target]
        hand = place_error.ARM.site(joints)
        middle = (cloud[:, :2].min(0) + cloud[:, :2].max(0)) / 2
        base = float(joints[0])  # The same joints stand behind both, so the hand's own frame is common up to 3 degrees.
        near = [other for i, other in enumerate(scene.clouds) if i != target and np.linalg.norm(other[:, :2] - middle, axis=1).min() < .06]
        return dict(pixels=int(pixels), piece=drawn([cloud], middle, base), near=drawn(near, middle, base), away=float(np.linalg.norm(middle - hand[:2]) * 1e3))
    except Exception as error:
        return dict(error=repr(error)[:150])


def pairs_of(rows):
    points, best = np.array([numbers(row) for row in rows]), {}
    for i, j in cKDTree(points).query_pairs(1., p=np.inf):
        a, b = rows[i], rows[j]
        if a['folder_name'] == b['folder_name']:
            continue
        key = tuple(sorted((a['folder_name'], b['folder_name'])))
        if key not in best or a['tick'] + b['tick'] < best[key][0]:
            best[key] = a['tick'] + b['tick'], a, b
    return [(a, b, differ(a, b)) for _, a, b in best.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pairs', type=int, default=400)
    parser.add_argument('--processes', type=int, default=5)
    args = parser.parse_args()
    where = {Path(job['folder']).name: job['folder'] for job in json.loads((args.folder / 'ordinary.json').read_text())}
    rows = [json.loads(line) for line in (args.folder / 'ordinary.jsonl').read_text().splitlines()]
    whole = [row for row in rows if 'error' not in row]
    final = {row['folder_name']: row for row in whole}  # The last row stands at the closing.
    found, rng, chosen = pairs_of(whole), np.random.default_rng(1), []
    print(f"{len(found)} pairs of recordings have a look-alike moment; they differ in {np.mean([bool(why) for *_, why in found]):.0%}", dict(Counter(why for *_, why in found)))
    for some in ([p for p in found if p[2]], [p for p in found if not p[2]]):
        chosen += [some[k] for k in rng.permutation(len(some))[:args.pairs]]
    jobs = sorted({(where[row['folder_name']], row['tick']) for a, b, _ in chosen for row in (a, b)})
    with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (args.data,)) as pool:
        views = dict(zip(jobs, pool.map(look, jobs, chunksize=8)))
    share = lambda p, q: float((p & q).sum() / max(1, (p | q).sum()))
    lines = []
    for a, b, why in chosen:
        u, v = (views[where[row['folder_name']], row['tick']] for row in (a, b))
        if 'error' in u or 'error' in v:
            continue
        lines.append(dict(why=why, a=a['folder_name'], b=b['folder_name'], ticks=[a['tick'], b['tick']], seen=int(u['pixels'] >= SEEN) + int(v['pixels'] >= SEEN), overlap=share(u['piece'], v['piece']), neighbours=share(u['near'], v['near']), away=(u['away'] + v['away']) / 2,
                          same_scene=a['pile'] == b['pile'] and a['target'] == b['target'], grasps_apart=float(abs((final[a['folder_name']]['facing'] - final[b['folder_name']]['facing'] + 90) % 180 - 90))))
    args.out.write_text(json.dumps(lines))
    print(len(lines), 'pairs looked at;', sum('error' in v for v in views.values()), 'moments could not be')
    print(f"{'':<34}    n   in view: both  one  none | lie the same (overlap >= {SAME}) | overlap 25/50/75% | hand from piece, mm")
    for words, test in (('answers differ', lambda r: r['why']), ('  of these by the turn', lambda r: r['why'] == 'turn'), ('  of these by the place', lambda r: r['why'] == 'place'), ('answers agree', lambda r: not r['why'])):
        some = [row for row in lines if test(row)]
        if some:
            print(f"{words:<34} {len(some):>4}   {np.mean([r['seen'] == 2 for r in some]):8.0%} {np.mean([r['seen'] == 1 for r in some]):5.0%} {np.mean([r['seen'] == 0 for r in some]):5.0%} | {np.mean([r['overlap'] >= SAME for r in some]):8.0%}                        | {np.percentile([r['overlap'] for r in some], [25, 50, 75]).round(2).tolist()} | {np.median([r['away'] for r in some]):.0f}")
    print('\nof all look-alike pairs with the SAME LIE, how many get a different answer; weighted to all pairs of recordings')
    total = {True: sum(bool(why) for *_, why in found), False: sum(not why for *_, why in found)}
    for words, test in (('same lie', lambda r: r['overlap'] >= SAME), ('another lie', lambda r: r['overlap'] < SAME), ('in view of both', lambda r: r['seen'] == 2), ('in view of none', lambda r: r['seen'] == 0), ('same lie, in view of none', lambda r: r['seen'] == 0 and r['overlap'] >= SAME)):
        weight = {kind: np.mean([bool(test(r)) for r in lines if bool(r['why']) == kind]) * total[kind] for kind in (True, False)}
        print(f"  {words:<28} {weight[True] / max(1e-9, weight[True] + weight[False]):.0%} of about {weight[True] + weight[False]:.0f} pairs")


if __name__ == '__main__':
    main()
