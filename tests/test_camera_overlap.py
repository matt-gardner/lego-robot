"""The camera's lens and circuit board may not pass through pieces, although the engine lets them."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from so101 import demo_recorder
from so101.arm_planner import Camera, rotation
from so101.trajectory_data import load_trajectory

DATA = Path('/mnt/dockyard/lego-robot-data/data')
QUAT = '0.958280 -0.285792 -0.001556 0.004547'
MJCF = f'''<mujoco><worldbody><body name="gripper">
<geom name="wrist_camera_pcb" type="box" size="0.019 0.019 0.0005" pos="-0.00101 0.05958 -0.04515" quat="{QUAT}"/>
<geom name="wrist_camera_lens" type="cylinder" size="0.007 0.00475" pos="-0.00298 0.05669 -0.04954" quat="{QUAT}"/>
</body></worldbody></mujoco>'''
HAND = np.array([.2, .05, .15, np.cos(.3), 0., np.sin(.3), 0.])


def at(camera, start, outward=0., sideways=0.):
    """World point displaced from a camera part along the way it looks, and across that."""
    local = start + camera.turn @ [sideways, 0., camera.outward * outward]
    return [HAND[:3] + rotation(HAND[3:]) @ local]


def test_depth_is_measured_into_the_lens_and_past_the_boards_outer_face():
    camera = Camera(MJCF)
    assert camera.depth(HAND, at(camera, camera.lens, outward=.00475 - .002)) == pytest.approx(.002, abs=1e-6)
    assert camera.depth(HAND, at(camera, camera.lens, outward=.006)) == 0
    assert camera.depth(HAND, at(camera, camera.board, outward=-.001, sideways=.015)) == pytest.approx(.0015, abs=1e-6)  # Behind it, in the gap.
    assert camera.depth(HAND, at(camera, camera.board, outward=.001, sideways=.015)) == 0
    assert camera.depth(HAND, at(camera, camera.board, outward=-.004, sideways=.015)) == 0  # Behind the solid plate.
    assert camera.depth(HAND, np.empty((0, 3))) == 0


def test_a_good_outcome_is_refused_when_the_camera_passed_through_a_piece():
    demo = object.__new__(demo_recorder.Demonstration)
    demo.recorder = SimpleNamespace(behind=lambda: 2.)
    for overlap, kept in ((0., True), (.9, True), (1.1, False)):
        demo.camera_overlap = lambda: overlap
        success, report = demo.with_camera(True, dict(slip_mm=0.))
        assert success == kept and report['camera_overlap_mm'] == overlap and ('failure' in report) != kept
    assert demo.with_camera(False, dict(failure='piece was dropped')) == (False, dict(failure='piece was dropped', camera_overlap_mm=1.1, behind_deg=2.))


@pytest.mark.parametrize('name, refused', (
    ('pile_0821/traj_da13e0c898bf2d9afbad', True), ('pile_0919/traj_eb47dfbed8f49da74cb4', True), ('pile_1289/traj_f5a2ce12e40e29ad6c46', True),
    ('pile_1106/traj_4785f34800b4fc28b14e', True), ('pile_0924/traj_32da46e0eac5ad7a38ee', False), ('pile_1495/traj_73a678db4a2fdf634922', False)))
def test_recordings_with_the_camera_inside_a_piece_are_recognized(name, refused):
    if not (DATA / 'trajectories' / name).is_dir():
        pytest.skip('recordings are not mounted')
    trajectory = load_trajectory(DATA / 'trajectories' / name)
    camera = Camera(json.loads((DATA / 'robot' / f"robot-{trajectory.doc['robot_sha256']}.json").read_text())['mjcf_source'])
    overlap = camera.overlap(trajectory['arm_poses_xyz_wxyz'][:, 4], trajectory['body_poses_xyz_wxyz'], trajectory.pile.part_bytes)
    assert (overlap * 1e3 > demo_recorder.CAMERA_OVERLAP_MM) == refused
