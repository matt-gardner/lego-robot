"""Do the place endings look like a hand about to grasp? usage: endings_against_grasps.py DATA OUT_DIR [--each 100]

No simulation, no training renderer. ENDINGS: windows of round-3-addition-place-endings from the decision on. GRASPS: windows of older grasp corrections (windows.json groups) with the hand 2 to 9 mm beside, 5 to 13 mm above
where the recording closes and up to 14 degrees off: where round 1's model hesitates; there 97% close. What the policy can tell them apart by: the command and goal it is given, the jaws, and where the piece lies in the wrist picture.
Fixed before looking. "Alike": jaws within 0.05 rad (order and measured), the piece's centre in the hand's frame within 8 mm of that of at least one GRASP window of a piece whose longest side differs by at most 8 mm.
sheet.png: wrist pictures drawn at random, upper rows endings (piece held; jaws just opened), lower rows grasps.
"""
import argparse
import json
import os
from pathlib import Path

import place_error
import cv2
import numpy as np
from PIL import Image, ImageDraw

from closing_windows import HOST, ROW
from render_takeover import INK, PAPER, font
from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping
from so101 import pose_picture
from so101.trajectory_data import load_trajectory


def rows_of(folder, wanted=None):
    recording = load_trajectory(folder, piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
    told, joints, bodies, times = recording['requested_joint_targets_rad'].astype(float), recording['tick_joint_positions_rad'].astype(float), recording['body_poses_xyz_wxyz'].astype(float), recording['time_s']
    begin, target, found = recording.doc['correction']['decision_tick'], recording.command['target_index'], []
    cloud = planner.surface_points(recording.pile.part_bytes[target])
    size = float(np.ptp(cloud, axis=0).max() * 1e3)
    shut = told[:, 5] < grasping.SHUT
    ticks = [round(begin + k * ROW) for k in wanted] if wanted is not None else [round(begin + k * ROW) for k in range(0, int((len(told) - begin) / ROW), 5)]
    for tick in ticks:
        pose = bodies[min(len(bodies) - 1, int(np.searchsorted(times, tick * .002 - 1e-6)))][target]
        hand = place_error.ARM.site(joints[tick])
        middle = planner.rotation(pose[3:]) @ ((cloud.min(0) + cloud.max(0)) / 2) + pose[:3]
        found.append(dict(folder=str(folder), tick=int(tick), size=size, jaw=float(joints[tick, 5]), order=float(told[max(0, tick - 1), 5]), centre=(planner.rotation(hand[3:]).T @ (middle - hand[:3]) * 1e3).tolist(),
                          shut=bool(shut[tick]), closes=bool((shut[tick:tick + round(48 * ROW)] & ~shut[tick]).any())))
    return found


def picture(row):
    recording = load_trajectory(Path(row['folder']), piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
    view = pose_picture.PosePicture(recording.parts, recording.static_boxes, recording.command['target_index'], 420, 330, fine=False)
    frame = min(len(recording['body_poses_xyz_wxyz']) - 1, int(np.searchsorted(recording.observation_ticks, row['tick'])))
    view.pose(recording['body_poses_xyz_wxyz'][frame], recording['arm_poses_xyz_wxyz'][frame])
    image = cv2.resize(view.wrist(), (240, 180), interpolation=cv2.INTER_AREA)
    page = Image.new('RGB', (240, 22), PAPER)
    ImageDraw.Draw(page).text((4, 3), row['title'], font=font(13), fill=INK)
    return np.vstack([image, np.asarray(page)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--each', type=int, default=100)
    args = parser.parse_args()
    place_error.begin(args.data)
    rng, root = np.random.default_rng(1), str(place_error.DATA.parent) + '/'
    real = lambda folder: Path(os.readlink(folder).replace(HOST, root)) if Path(folder).is_symlink() else Path(folder)
    sets = json.loads((args.out / 'windows.json').read_text())
    pick = lambda some: [some[i] for i in rng.permutation(len(some))[:args.each]]
    grasps, endings = [], []
    for job in pick([row for row in sets if row['command'] == 'grasp' and row['set'] in ('None', 'grasp-attempts-tonight') and row['closes'] is not None and row['moment'] != 'close and lift']):
        near = [k for k, look in enumerate(job['looks']) if 2 <= look[1] <= 9 and 5 <= look[2] <= 13 and look[3] <= 14]
        if near:
            grasps += rows_of(real(job['folder']), near[::3])
    for job in pick([row for row in sets if row['set'] == 'round-3-addition-place-endings']):
        some = rows_of(real(job['folder']))
        endings.append(some)
    print('grasp windows', len(grasps), 'from', len({row['folder'] for row in grasps}), 'recordings; endings', len(endings), 'recordings,', sum(map(len, endings)), 'windows (every fifth)')
    q = lambda values: np.percentile(values, [10, 50, 90]).round(2).tolist()
    flat = [row for some in endings for row in some]
    jaws, orders, centres, sizes = (np.array([row[key] for row in grasps]) for key in ('jaw', 'order', 'centre', 'size'))
    for row in flat:
        row['alike'] = bool(np.any((abs(jaws - row['jaw']) <= .05) & (abs(orders - row['order']) <= .05) & (abs(sizes - row['size']) <= 8) & (np.linalg.norm(centres - row['centre'], axis=1) <= 8)))
    print('grasps: jaw measured', q(jaws), 'order', q(orders), 'closing within the window', f"{np.mean([row['closes'] for row in grasps]):.0%}")
    for name, some in (('endings at the decision', [rows[0] for rows in endings]), ('all endings windows', flat), ('  jaws shut', [row for row in flat if row['shut']]), ('  jaws open', [row for row in flat if not row['shut']])):
        if some:
            print(f"{name}: {len(some)}; jaws told shut {np.mean([row['shut'] for row in some]):.0%}; jaw {q([row['jaw'] for row in some])}; piece from the hand {q([np.linalg.norm(row['centre']) for row in some])} mm; ALIKE {np.mean([row['alike'] for row in some]):.0%}; closes again {np.mean([row['closes'] for row in some]):.0%}")
    (args.out / 'endings.json').write_text(json.dumps(dict(grasps=grasps, endings=endings)))
    held, opened, alike = [row for row in flat if row['shut']], [row for row in flat if not row['shut']], [row for row in flat if row['alike']]
    chosen = []
    for name, some in (('held', held), ('open', opened), ('ALIKE', alike), ('grasp', grasps), ('grasp', grasps)):
        line = [dict(some[i], title=f"{name}: jaw {some[i]['jaw']:.2f}, piece {some[i]['size']:.0f} mm") for i in rng.permutation(len(some))[:6]]
        cells = [picture(row) for row in line]
        chosen.append(np.hstack(cells + [np.full_like(chosen[0][:, :240] if chosen else cells[0], 255)] * (6 - len(cells))) if cells else np.full((202, 1440, 3), 255, np.uint8))
    cv2.imwrite(str(args.out / 'endings-sheet.png'), np.vstack(chosen)[..., ::-1])


if __name__ == '__main__':
    main()
