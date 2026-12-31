"""Whether hands that rose to look could have looked from clearly lower. usage: lower_look.py NAME     for the recordings of results/NAME/ways.json that pass only by the rule for a needed rise

For each height of the look from 25 mm on: is there a pose that holds the told point in the middle, is the way there free, and does the camera have the piece at its end (or on the way)? The recordings look from 85 mm."""
import json
from pathlib import Path
import sys
import types

import turn_data  # First: sets thread counts before numpy.
import numpy as np

from elsewhere import RISES
from hemmed_make import LadderLook
import look_first_replan as looking
import new_starts
from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping
from so101.trajectory_data import load_trajectory

E = Path('/mnt/data/lego-planner-takeover')
name = sys.argv[1]
arm = new_starts.begin(E / 'data')
limits = np.asarray(arm.world.arm_limits(), float)
ways, rows = json.loads((E / 'results' / name / 'ways.json').read_text()), {row['id']: row for row in map(json.loads, (E / 'results' / name / 'rows.jsonl').read_text().splitlines()) if 'id' in row}
for key, way in ways.items():
    if 'by_the_new_rule' not in way:
        continue
    recording = load_trajectory(Path(rows[key]['folder']), piles=E / 'data/piles', robots=E / 'data/robot')
    correction, target = recording.doc['correction'], recording.command['target_index']
    tick = correction['decision_tick']
    frame = int(np.searchsorted(recording.observation_ticks, tick, side='right')) - 1
    scene = planner.Scene(recording.pile.part_bytes, recording['body_poses_xyz_wxyz'][frame].astype(float), [])
    joints, told = recording['requested_joint_targets_rad'][tick - 1].astype(float), looking.told_point(correction['attempt'], scene, target)[0]
    eye, obstacles, hand = looking.Eye(arm, scene, target), grasping.Obstacles(scene, target), types.SimpleNamespace(arm=arm)
    free = lambda path, touch=False: LadderLook.free(hand, obstacles, path, touch)
    look, found = correction['tries'][-1]['look'], []
    for height in (.025, .035, .045, .055, .065, .075, .085):
        for rise in (0., *RISES):
            up = joints if not rise else (None if (q := grasping.move_hand(arm, joints, (0., 0., rise))) is None else np.r_[q, joints[5]])
            path = None if up is None else looking.look_way(arm, up, np.zeros(6), told, height, limits)
            if path is None or not free(path) or rise and not free(np.linspace(joints, up, 8), True):
                continue
            seen = next((q for q in path[::17] if looking.enough(eye.look(q, scene.poses))), None)
            if seen is not None:
                top = max(arm.site(q)[2] for q in (*np.linspace(joints, up, 8), *path[::17]))
                found.append(f'{height * 1e3:.0f}: top {(top - planner.TABLE_Z) * 1e3:.0f}')
                break
        else:
            found.append(f'{height * 1e3:.0f}: -')
    print(key[:9], correction['elsewhere']['start'], 'start', way['start_high_mm'], 'highest over ends', way['highest_over_ends_mm'], 'rises', look.get('rises_mm'), '| look height: highest point, mm:', '; '.join(found), flush=True)
