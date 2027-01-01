"""When does a PLACE first see its piece well? For the rule the grasps have had since Dec 27: no roll is taught before (coordinator, Dec 31 20:2xZ).
The grasps' frames were measured with rendered pixels. Here geometry alone: the middle of the piece lies inside the wrist picture by a margin. The margin is fitted on half of the grasps whose turn before seeing counts, and checked on the other half.
CPU. usage: place_seen.py      -> place-seen-{ordinary,corrections}.json {recording id: {seen, start, closes, turn, blind}}"""
from collections import Counter
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
DATA, W = Path(os.environ['LEGO_ROOT']) / 'data', Path(__file__).parent
MARGINS = (-40, -20, -10, 0, 10, 20, 30, 40, 60)


def one(job):
    """For every margin the first frame from ``start`` on in which the piece is inside, and the roll at every frame needed."""
    from scipy.spatial.transform import Rotation
    from so101.control_model.seen_command import FOCAL, HEIGHT, IN_FRONT, WIDTH
    from so101.control_model.seen_scene import wrist_rig
    from so101.trajectory_data import load_trajectory
    rid, folder, start = job
    try:
        t, rig = load_trajectory(folder), wrist_rig()
        roll, phase = np.degrees(np.asarray(t['joint_positions_rad'])[:, 4]), np.asarray(t['phase']).astype(str)
        begins = lambda flags: np.flatnonzero(flags & ~np.r_[False, flags[:-1]])
        lifts = begins(phase == 'lift')
        lift = lifts[-1:]
        if len(lifts) > 1:  # The last grasp counts, from where its own way there begins.
            way = begins(phase == 'approach')
            start = int(max([start, *way[way < lift[0]][-1:]]))
        if not len(lift) or lift[0] <= start:
            return rid, None
        end, own = int(lift[0]), t.command['target_index']
        body, link = np.asarray(t['body_poses_xyz_wxyz'])[:end + 1, own, :3], np.asarray(t['arm_poses_xyz_wxyz'])[:end + 1, rig['link']]
        turn = Rotation.from_quat(np.roll(link[:, 3:], -1, axis=1)).as_matrix()
        origin, axes = link[:, :3] + turn @ np.asarray(rig['pos'], float), turn @ (np.asarray(rig['rot'], float) * [1., -1., -1.])
        at = np.einsum('ni,nij->nj', body - origin, axes)
        with np.errstate(divide='ignore', invalid='ignore'):
            x, y = at[:, 0] / at[:, 2] * FOCAL, at[:, 1] / at[:, 2] * FOCAL
        inside = np.minimum(WIDTH / 2 - np.abs(x), HEIGHT / 2 - np.abs(y))
        inside[at[:, 2] <= IN_FRONT] = -1e3
        first = [next((int(f) for f in np.flatnonzero(inside[start:] >= m) + start), None) for m in MARGINS]
        shut = np.flatnonzero(phase == 'close')
        return rid, dict(first=first, start=start, closes=int(shut[0]) if len(shut) else end, roll=[round(float(v), 2) for v in roll[:end + 1]])
    except Exception as error:
        return rid, dict(error=repr(error)[:150])


def main():
    from so101.sft_view import SftView, current
    known = {part: json.loads((W / f'blind-round-rl52/{part}.json').read_text()) for part in ('ordinary', 'corrections')}
    for part, root, least in (('ordinary', DATA / 'sft-audited-20261226', 5.), ('corrections', DATA / 'corrections/round-rl52/sft', 15.)):
        view = SftView(root / 'revisions' / current(root))
        report, sides = view.report, json.loads((W / f"roll-side-{'round-rl52' if part == 'corrections' else 'sft-audited-20261226'}.json").read_text())
        where = lambda rid: str(view.trajectories / report['recordings'][rid]['trajectory'])
        entries = report.get('corrections', {})
        begin = lambda rid: int((entries.get(rid) or {}).get('decision_frame') or 15)
        rng = np.random.default_rng(0)
        grasps = sorted(rid for rid, row in known[part].items() if rid in report['recordings'] and row['seen'] is not None and 0 < row['seen'] < 100000 and row['seen'] > row['start'] + 3)
        grasps = [grasps[i] for i in rng.permutation(len(grasps))[:1500]]
        places = [rid for rid, row in sides.items() if row.get('task') == 'place' and row.get('windows')]
        jobs = [(rid, where(rid), known[part][rid]['start']) for rid in grasps] + [(rid, where(rid), begin(rid)) for rid in places]
        with get_context('spawn').Pool(3) as pool:
            found = dict(pool.imap_unordered(one, jobs, 16))
        print(f"== {part}: {len(grasps)} grasps to check with, {len(places)} places with an approach; errors", Counter(r['error'][:60] for r in found.values() if r and 'error' in r), 'nothing to do', sum(r is None for r in found.values()))
        ok = [rid for rid in grasps if found.get(rid) and 'error' not in found[rid]]
        fit = [rid for rid in ok if int(hashlib.sha256(rid.encode()).hexdigest(), 16) % 2]
        test = [rid for rid in ok if rid not in set(fit)]
        off = lambda ids, k: np.array([(found[r]['first'][k] if found[r]['first'][k] is not None else found[r]['closes']) - known[part][r]['seen'] for r in ids])
        for k, m in enumerate(MARGINS):
            o = off(fit, k)
            print(f'   margin {m:4} px: frames after the measured one, 10/50/90% {np.percentile(o, [10, 50, 90])}, mean distance {np.abs(o).mean():.1f}')
        best = int(np.argmin([np.abs(off(fit, k)).mean() for k in range(len(MARGINS))]))

        def row_of(rid, seen):
            r = found[rid]
            seen = r['closes'] if seen is None else seen
            turn = r['roll'][min(seen, len(r['roll']) - 1)] - r['roll'][min(r['start'], len(r['roll']) - 1)]
            return dict(seen=int(seen), start=r['start'], closes=r['closes'], turn=round(turn, 1), blind=bool(abs(turn) >= least))
        o = off(test, best)
        same = [(row_of(r, found[r]['first'][best])['blind'], row_of(r, known[part][r]['seen'])['blind']) for r in test]
        print(f"   taken: {MARGINS[best]} px. On the other {len(test)} grasps: frames off 10/50/90% {np.percentile(o, [10, 50, 90])}; 'turns {least:.0f} degrees before seeing' the same in {np.mean([a == b for a, b in same]):.0%}, said but not measured {sum(a and not b for a, b in same)}, missed {sum(b and not a for a, b in same)}")
        out = {rid: row_of(rid, found[rid]['first'][best]) for rid in places if found.get(rid) and 'error' not in found[rid]}
        (W / f'place-seen-{part}.json').write_text(json.dumps(out))
        blind = [r for r in out.values() if r['blind']]
        print(f"   PLACES: {len(out)}, of them turn {least:.0f} degrees or more before they see the piece: {len(blind)} ({len(blind) / max(len(out), 1):.0%}); that turn, median {np.median([abs(r['turn']) for r in blind]) if blind else 0:.0f} deg", flush=True)


if __name__ == '__main__':
    main()
