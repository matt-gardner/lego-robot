"""Chooses the answers of rest_stretch.py to publish. usage: choose_rest.py OUT CHOSEN

Left out: answers that begin over 10 mm above their grasp and are within 10 mm of its height with over 10 degrees or 8 mm still to go. A scene counts if of what is left
"right" turns under 10 degrees and another lie over 10. CHOSEN gets near/ and far/ with links.
"""
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys

import place_error  # First: sets thread counts before numpy.
import numpy as np

from so101 import arm_planner as planner
from turned_near_piece import between, closing_way

out, chosen = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
place_error.begin(Path('/mnt/data/lego-planner-takeover/data'))
arm = place_error.ARM


def early_down(folder):
    with np.load(folder / 'motion.npz', allow_pickle=False) as file:
        joints, phases, tick = file['tick_joint_positions_rad'], file['tick_phase'], json.loads((folder / 'trajectory.json').read_text())['correction']['decision_tick']
    close = tick + int(np.flatnonzero(phases[tick:] == 'close')[0])
    hands, end = np.array([arm.site(joints[t].astype(float)) for t in range(tick, close + 1, 10)]), arm.site(joints[close].astype(float))
    if hands[0, 2] - end[2] < .010:
        return False
    low = int(np.argmax(hands[:, 2] - end[2] < .010))
    turn = between(closing_way(planner.rotation(hands[low, 3:])), closing_way(planner.rotation(end[3:])))
    return bool(np.degrees(turn) > 10 or np.linalg.norm(hands[low, :2] - end[:2]) > .008)


shutil.rmtree(chosen, ignore_errors=True)
for band in ('near', 'far'):
    left, scenes, answers, piles = Counter(), 0, Counter(), Counter()
    for path in sorted((out / 'states').glob('*.json')):
        state = json.loads(path.read_text())
        if state['job']['band'] != band:
            continue
        works = [row for row in state['rows'] if row['result'] == 'works']
        fine = [row for row in works if not early_down(Path(row['saved']))]
        left['comes down too early'] += len(works) - len(fine)
        if not any(row['lie'] == 'right' and abs(row['turns_deg']) < 10 for row in fine) or not any(row['lie'] != 'right' and abs(row['turns_deg']) > 10 for row in fine):
            left['scene without both kinds of lie'] += len(fine)
            continue
        scenes += 1
        piles[state['job']['name'].split('-')[0]] += 1
        for row in fine:
            answers[row['lie']] += 1
            folder = Path(row['saved']).resolve()
            place = chosen / band / 'trajectories' / folder.parent.name
            place.mkdir(parents=True, exist_ok=True)
            os.symlink(folder, place / folder.name)
    print(band, scenes, 'scenes,', sum(answers.values()), 'answers', dict(answers), len(piles), 'piles, at most', max(piles.values()), 'from one; left out', dict(left))
