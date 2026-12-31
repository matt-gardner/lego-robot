"""loop_worker.first_seen and begun_with: which moment of a failed play is asked about first."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parents[1] / part) for part in ('experiments/planner_takeover', 'scripts', 'src')]
import loop_answers
import loop_worker

DT = loop_worker.demo_recorder.DT


def asked(monkeypatch, pixels, touched=None, closes=None):
    """Four decisions, 100 ticks apart. ``pixels``: of the piece at each."""
    told = np.zeros((500, 6))
    told[:, 5] = 1.
    if closes is not None:
        told[closes:, 5] = loop_worker.grasping.SHUT - .01
    motion = dict(tick_joint_positions_rad=np.arange(500.)[:, None] * np.ones(6), body_poses_xyz_wxyz=np.zeros((500, 1, 7)), time_s=np.arange(500) * DT, requested_joint_targets_rad=told)
    monkeypatch.setattr(loop_worker.planner, 'Scene', lambda parts, poses, walls: SimpleNamespace(poses=poses))
    monkeypatch.setattr(loop_worker.side.turning, 'in_view', lambda arm, scene, target, joints, poses: (pixels[round(joints[0]) // 100 - 1], 1.))
    monkeypatch.setattr(loop_answers.look, 'free', [0, 1, 2, 3], raising=False)
    line = dict(target=0, outcome=dict(touches=dict(rows=[[0, []]] + ([[touched, [[5, 0, .1]]]] if touched else []))))
    recording = SimpleNamespace(pile=SimpleNamespace(part_bytes=[]), static_boxes=[])
    return loop_worker.first_seen(None, line, recording, motion, dict(time_s=np.array([100, 200, 300, 400]) * DT))


@pytest.mark.parametrize('more, k', [(dict(), 2), (dict(touched=350), 2), (dict(touched=300), None), (dict(closes=250), None)])
def test_first_seen(monkeypatch, more, k):
    assert asked(monkeypatch, (0, 199, 200, 5000), **more) == k


def test_never_seen(monkeypatch):
    assert asked(monkeypatch, (0, 0, 0, 0)) is None


def test_comes_first_and_near_ones_go():
    apart = lambda a, b: abs(a - b) * .2
    first = [(3, 'aims wrong', 'grasps', False), (6, 'closes empty', 'grasps', False)]
    assert loop_worker.begun_with(first, 2, 'on the way', apart) == [(2, 'on the way', None, False), first[1]]
