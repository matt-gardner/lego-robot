"""How well the hand stands when the jaws start to close, and whether it moved a neighbour on its way: new answers beside the old ones of the same hands. usage: closing_check.py DATA NEW.json OLD.json [OLD.json ...]

NEW: a list whose scenes are named as in the OLD ones. Off by: millimetres and degrees from the nearest grasp that fits where the pieces lie at the closing. Neighbour: the farthest that any other piece
moved from the decision until then, more than 0.5 mm counts as touched.
"""
import json
from pathlib import Path
import sys

import place_error
import numpy as np

from from_rest import Judge
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory


def study(folder):
    recording = load_trajectory(Path(folder), piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
    begin, target = recording.doc['correction']['decision_tick'], recording.command['target_index']
    closes = begin + int(np.flatnonzero(recording['tick_phase'][begin:] == 'close')[0])
    poses, ticks = recording['body_poses_xyz_wxyz'].astype(float), recording.observation_ticks
    first, last = (min(len(ticks) - 1, int(np.searchsorted(ticks, tick))) for tick in (begin, closes))
    off = Judge(recording, target)(poses[last], recording['tick_joint_positions_rad'][min(closes, len(recording['tick_joint_positions_rad']) - 1)])
    way = np.linalg.norm(poses[first:last + 1, :, :3] - poses[first, :, :3], axis=2).max(0) * 1e3
    return dict(s=(closes - begin) * DT, turn=abs(off['turn']) if off else np.nan, level=off['level'] if off else np.nan, high=abs(off['high']) if off else np.nan, target=way[target], other=np.delete(way, target).max(initial=0.))


def main():
    place_error.begin(Path(sys.argv[1]))
    lists = [{scene['scene']: scene for scene in json.loads(Path(path).read_text())['scenes']} for path in sys.argv[2:]]
    name = lambda entry: entry['id'].split('-t')[0].rsplit('-t', 1)[0]
    rows = {(stay, side): [] for stay in (True, False) for side in ('old', 'new')}
    for scene, new in lists[0].items():
        old = next((known[scene] for known in lists[1:] if scene in known), None)
        for stay in (True, False):
            pair = [next((entry for entry in side['recordings'] if entry['stay'] == stay), None) if side else None for side in (old, new)]
            if all(pair):
                for side, entry in zip(('old', 'new'), pair):
                    rows[stay, side].append(study(entry['folder']))
    for (stay, side), some in rows.items():
        if some:
            get = lambda key: np.array([row[key] for row in some])
            print(f"{'stay' if stay else 'turn'} {side} {len(some):3}: closes after {np.median(get('s')):.2f} s; off at the closing, 50/90/100%: turn {np.nanpercentile(get('turn'), [50, 90, 100]).round(1)} deg, beside {np.nanpercentile(get('level'), [50, 90, 100]).round(1)} mm, height {np.nanpercentile(get('high'), [50, 90, 100]).round(1)} mm; "
                  f"no fitting grasp {np.isnan(get('turn')).sum()}; told piece moved over 0.5 mm {np.sum(get('target') > .5)}, a neighbour {np.sum(get('other') > .5)} (most {get('other').max():.1f} mm)")


if __name__ == '__main__':
    main()
