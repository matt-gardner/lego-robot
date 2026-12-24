"""The bookkeeping of planner_takeover.py, and grasp_continuation_checks.py in a process of its own because of the engine."""
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

FOLDER = Path(__file__).parent
sys.path.insert(0, str(FOLDER.parent / 'scripts'))

import planner_takeover as takeover
from so101.policy_trial import next_frame_tick


def test_checks_pass_in_their_own_process():
    environment = {name: value for name, value in os.environ.items() if not name.startswith(('LEGOPHYS_', 'PYTEST_'))}
    environment['PYTHONPATH'] = os.pathsep.join([str(FOLDER.parent / 'src'), str(FOLDER), environment.get('PYTHONPATH', '')])
    result = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-rs', '-p', 'no:cacheprovider', str(FOLDER / 'grasp_continuation_checks.py')],
                            capture_output=True, text=True, env=environment, cwd=FOLDER.parent)
    assert result.returncode == 0, result.stdout + result.stderr
    if skipped := re.search(r'(\d+) skipped', result.stdout):
        pytest.skip(f'{skipped[0]} without the pinned engine or robot model; the other checks passed')


def test_targets_are_read_at_camera_frames_from_the_present_one_on():
    told = np.arange(200.)[:, None]  # What tick i was told is i.
    first = next_frame_tick(3)
    rows = takeover.at_frames(told, first, 5)[:, 0]
    np.testing.assert_array_equal(rows, [first, *map(next_frame_tick, (4, 5, 6, 7))])
    assert len(takeover.at_frames(told, first, 50)) == 50 and takeover.at_frames(told, first, 50)[-1, 0] == 199
    assert len(takeover.at_frames(told, first)) == 9 and takeover.at_frames(told, first)[-1, 0] == next_frame_tick(11)


def test_decisions_come_from_the_saved_plans_or_else_every_half_second():
    motion = dict(requested_joint_targets_rad=np.zeros((2000, 6)))
    found = takeover.decisions(motion, None, 1417)
    assert [tick for tick, _ in found] == [1417, 1667, 1917] and all(len(plan) == 50 for _, plan in found)
    plans = dict(time_s=[2.834, 3.334], plan_rad=np.ones((2, 50, 6)))
    assert [tick for tick, _ in takeover.decisions(motion, plans, 1417)] == [1417, 1667]
