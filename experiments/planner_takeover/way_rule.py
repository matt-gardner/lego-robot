"""A second version of the way rule, tried on what only the way rule dropped. usage: way_rule.py DATA OUT_DIR RESULTS_DIR [RESULTS_DIR ...]

Coordinator's version of 28 Dec: the hand's way from the decision to the closing is at most 1.15 times (level + height distance), AND it has no reversal in height over 3 mm (up and down again, or down and up again), AND it is never over
1.6 times the straight one. "Over at one height, then straight down" is by geometry already up to 1.41 times the straight way.
reversal   the smaller of the largest rise after a low point and the largest fall after a high point, mm
OUT_DIR: way-rule.json (all, with ``lets_in``), ways-<n>.png (from above, from the side, speed) and pictures-<n>.png of those that would come in
"""
import json
from pathlib import Path
import sys

import place_error
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import hand_sheets
from so101 import pose_picture
from so101.trajectory_data import load_trajectory


def measure(row, data):
    recording, arm = load_trajectory(Path(row['folder']), piles=data / 'piles', robots=data / 'robot'), place_error.ARM
    phases, joints, begin = recording['tick_phase'], recording['tick_joint_positions_rad'].astype(float), recording.doc['correction']['decision_tick']
    close = begin + int(np.flatnonzero(phases[begin:] == 'close')[0])
    way = np.array([arm.site(q)[:3] for q in joints[begin:close + 1:10]]) * 1e3
    straight, level, height = np.linalg.norm(way[-1] - way[0]), np.linalg.norm(way[-1, :2] - way[0, :2]), abs(way[-1, 2] - way[0, 2])
    z = way[:, 2]
    rise, fall = (z - np.minimum.accumulate(z)).max(), (np.maximum.accumulate(z) - z).max()
    length = row['detour'] * straight  # The audit's own length, so that both rules measure alike.
    corner, reversal = length / (level + height), min(rise, fall)
    return dict(row, corner=float(corner), reversal=float(reversal), rise=float(rise), level=float(level), height=float(height), fails=[name for name, bad in (('corner', corner > 1.15), ('reversal', reversal > 3), ('1.6', row['detour'] > 1.6)) if bad], way=way)


def main():
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(exist_ok=True)
    place_error.begin(data)
    pose_picture.PALE = ((.93, .93, .92), (.86, .86, .85), (.79, .79, .78))
    rows = []
    for folder in map(Path, sys.argv[3:]):
        some = [json.loads(line) for line in (folder / 'rows.jsonl').read_text().splitlines()]
        some = [measure(dict(row, round=folder.name), data) for row in some if row.get('named') == ['long way round'] and 'held up' not in row['made']]
        print(f"{folder.name}: way only {len(some)}, would come in {sum(not row['fails'] for row in some)}; the others fail by", {name: sum(name in row['fails'] for row in some) for name in ('corner', 'reversal', '1.6')})
        rows += some
    rows.sort(key=lambda row: (bool(row['fails']), row['detour']))
    chosen = [row for row in rows if not row['fails']]
    for n, row in enumerate(rows, 1):
        print(n if not row['fails'] else '-', row['round'], row['made'], row['kind'], f"way/straight {row['detour']:.2f}, way/corner {row['corner']:.2f}, reversal {row['reversal']:.1f}, beside {row['level']:.0f}, height {row['height']:.0f} mm, turn {row['start_turn']:.0f}", row['fails'], row['id'])
    for page in range(0, len(chosen), 8):
        some = chosen[page:page + 8]
        figure, axes = plt.subplots(3, len(some), figsize=(3.1 * len(some), 9), squeeze=False)
        for n, row in enumerate(some):
            way = row['way'] - row['way'][-1]
            along = -way[0, :2] / max(1e-9, np.linalg.norm(way[0, :2]))
            x, y, z = way[:, :2] @ along, way[:, :2] @ np.array([-along[1], along[0]]), way[:, 2]
            for axis, v in zip(axes[:2, n], (y, z)):
                axis.plot(x, v, color='#c2410c')
                axis.plot([x[0], 0], [v[0], 0], ':', color='gray')
                axis.plot(x[0], v[0], 'o', color='#2563eb')
                axis.plot(0, 0, 'x', color='green')
                axis.set_aspect('equal', 'datalim')
                axis.grid(alpha=.3)
            axes[0, n].set_title(f"{page + n + 1}  {row['detour']:.2f} / {row['corner']:.2f}\n{row['made']}", fontsize=9)
            axes[2, n].plot(np.arange(len(way) - 1) * .02, np.linalg.norm(np.diff(way, axis=0), axis=1) / .02, color='#c2410c')
            axes[2, n].grid(alpha=.3)
        for axis, name in zip(axes[:, 0], ('from above: sideways, mm', 'from the side: height, mm', 'speed, mm/s; s')):
            axis.set_ylabel(name)
        figure.tight_layout()
        figure.savefig(out / f'ways-{page // 8 + 1}.png', dpi=70)
        plt.close(figure)
    for page in range(0, len(chosen), 4):
        cv2.imwrite(str(out / f'pictures-{page // 4 + 1}.png'), np.vstack([hand_sheets.row_of(data, Path(row['folder']), f"{page + n + 1} {row['detour']:.2f} {row['made']}") for n, row in enumerate(chosen[page:page + 4])])[..., ::-1])
    (out / 'way-rule.json').write_text(json.dumps([dict({key: value for key, value in row.items() if key != 'way'}, lets_in=not row['fails']) for row in rows]))


if __name__ == '__main__':
    main()
