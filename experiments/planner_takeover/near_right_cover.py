"""Do the turned scenes hold hands that are nearly right already? usage: near_right_cover.py DATA OUT.json NAME=LIST.json ...

Nearly right: at most 15 mm beside and 15 mm above where the answer closes, and 5 to 15 degrees of wrist roll left (as most of the 157 decisions of near-right-play.json). Counted per list:
starts     answers whose FIRST state lies there (what is learnt from a standing hand, with the full second ahead)
passes     answers of which any later moment before the closing lies there, and for how long in all: the hand is then turning already
"""
import json
from pathlib import Path
import sys

import place_error
import numpy as np

from so101.demo_recorder import DT

BANDS = ((0, 5), (5, 15), (15, 30), (30, 91))


def main():
    place_error.begin(Path(sys.argv[1]))
    out = {}
    for item in sys.argv[3:]:
        name, _, path = item.partition('=')
        starts, seconds, passed, count, near_starts = dict.fromkeys(BANDS, 0), dict.fromkeys(BANDS, 0.), dict.fromkeys(BANDS, 0), 0, []
        for scene in json.loads(Path(path).read_text())['scenes']:
            for entry in scene['recordings']:
                folder = Path(entry['folder'])
                begin = json.loads((folder / 'trajectory.json').read_text())['correction']['decision_tick']
                with np.load(folder / 'motion.npz') as motion:
                    phases, joints = motion['tick_phase'], motion['tick_joint_positions_rad']
                close = begin + int(np.flatnonzero(phases[begin:] == 'close')[0])
                some = np.arange(begin, max(close, begin + 1), 25)  # Every 50 ms.
                hands = np.array([place_error.ARM.site(joints[tick].astype(float))[:3] for tick in some]) - place_error.ARM.site(joints[close].astype(float))[:3]
                beside, high, left = np.linalg.norm(hands[:, :2], axis=1) * 1e3, np.abs(hands[:, 2]) * 1e3, np.abs(np.degrees(joints[some, 4] - joints[close, 4]))
                near, count = (beside <= 15) & (high <= 15), count + 1
                for band in BANDS:
                    inside = near & (left >= band[0]) & (left < band[1])
                    starts[band] += bool(inside[0])
                    passed[band] += bool(inside[1:].any())
                    seconds[band] += inside[1:].sum() * 25 * DT
                if near[0]:
                    near_starts.append(scene['pile'])
        print(f'{name}: {count} answers, {len(near_starts)} start within 15/15 mm, on {len(set(near_starts))} piles')
        for band in BANDS:
            print(f'  {band[0]:>2} to {band[1]:<2} degrees left: start there {starts[band]:>5}, pass there {passed[band]:>5}, {seconds[band]:7.0f} s')
        out[name] = {f'{a}-{b}': dict(starts=starts[a, b], passes=passed[a, b], seconds=round(seconds[a, b], 1)) for a, b in BANDS}
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
