"""Does the hand push pieces away before it first closes (coordinator, Jan 1 00:00Z; found by 21f1f7ff)? Of every grasp and place: how far had any piece, and the ordered one, moved when the jaws first began to close low over the table? What the lessons of the way in should change first.
CPU. usage: way_in.py FOLDER[:ROUND]...      FOLDER below other-commands, or a folder with attempts.jsonl and motion/ (absolute). Prints one line a group."""
import json
import os
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np

P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'
ANY, OWN, FALL, LOW = 10., 5., .1, .07  # mm any piece, mm the ordered one (coordinator: 3 mm happens in most successes too); radians the jaws fall in one go; hand below this height, m.


def look(job):
    from push_panel import hand
    base, r = Path(job[0]), job[1]
    m, d = (np.load(base / k / f"{r['attempt']}.npz") for k in ('motion', 'decisions'))
    t, q, b = (np.asarray(m[k], float) for k in ('time_s', 'joint_positions_rad', 'body_poses_xyz_wxyz'))
    first = int(np.searchsorted(t, float(d['time_s'][0]) - 1e-6))
    t, q, b, jaw = t[first:] - t[first], q[first:], b[first:, :, :3], q[first:, 5]
    begins, f = None, 1
    while f < len(q) and begins is None:
        if jaw[f] < jaw[f - 1] - .003:
            begin = f - 1
            while f < len(q) - 1 and jaw[f + 1] < jaw[f] - .001:
                f += 1
            if jaw[begin] - jaw[f] > FALL and hand(q[begin])[2] < LOW:
                begins = begin
        f += 1
    own = r['target']
    rise, near = b[:, own, 2] - b[0, own, 2], np.linalg.norm(b[:, own] - np.array([hand(x) for x in q]), axis=1) < .04
    held = np.flatnonzero((rise > .012) & near)
    if len(held) and (begins is None or begins > held[0]):  # A wide piece: the jaws fell by less. They began where they were widest in the 3 s before it was held.
        low = int(np.searchsorted(t, t[held[0]] - 3.))
        begins = low + int(len(jaw[low:held[0] + 1]) - 1 - np.argmax(jaw[low:held[0] + 1][::-1]))
    until = len(q) - 1 if begins is None else begins
    moved = 1e3 * np.linalg.norm(b[:until + 1] - b[0], axis=2).max(0)
    return dict(attempt=r['attempt'], start=r['start'], command=r['command'], success=bool(r['success']), closes_s=None if begins is None else round(float(t[begins]), 1), own_mm=round(float(moved[own]), 1), any_mm=round(float(moved.max()), 1), pieces=len(moved))


def row(rows):
    n, share = len(rows), lambda own, key: f"{sum(r[key] > (OWN if key == 'own_mm' else ANY) for r in own)} of {len(own)}"
    good, bad = [r for r in rows if r['success']], [r for r in rows if not r['success']]
    return dict(plays=n, any_over_10mm=sum(r['any_mm'] > ANY for r in rows), ordered_over_5mm=sum(r['own_mm'] > OWN for r in rows), successes=f"any {share(good, 'any_mm')}, ordered {share(good, 'own_mm')}", failures=f"any {share(bad, 'any_mm')}, ordered {share(bad, 'own_mm')}",
                ordered_mm_where_moved=round(float(np.median([r['own_mm'] for r in rows if r['own_mm'] > OWN] or [0])), 1), never_closes=sum(r['closes_s'] is None for r in rows))


def main():
    for name in sys.argv[1:]:
        name, _, wanted = name.partition(':')
        base = Path(name) if name.startswith('/') else P / name / 'attempts'
        plays = [r for r in map(json.loads, (base / 'attempts.jsonl').read_text().splitlines()) if r['command'] in ('grasp', 'place') and (not wanted or str(r.get('round')) in wanted.split(','))]
        with Pool(6) as pool:
            rows = pool.map(look, [(str(base), r) for r in plays], chunksize=4)
        rest = [r for r in rows if 'any' not in r['start']]
        for group, own in (('grasps', [r for r in rest if r['command'] == 'grasp']), ('places', [r for r in rest if r['command'] == 'place']), ('together', rest)):
            if own:
                print(f'{base.parent.name if not wanted else "loop round " + wanted}, {group} from rest:', json.dumps(row(own)))


if __name__ == '__main__':
    main()
