"""Whether a recording did what it was told, judged from its saved motion alone.

The recorder decides ``success`` while it runs. This is a second opinion that ignores
that flag, so a gap in the recorder's checks does not put bad examples into training.
It has no contact forces: it cannot tell a pinched piece from a pushed one.
"""
from functools import lru_cache
import json
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from so101.arm_planner import (CARRIED_ALONG, VIEW_PIXELS, Scene, WristView, carried_along, covered, image_position, resting_centre, rotation,
                               surface_points)

CONTAINER_DATA = '/mnt/dockyard/lego-robot-data'
GRIPPER = 4  # Row of the gripper in ``arm_poses_xyz_wxyz``.
RISE, LEFT_BEHIND = .01, .02  # Metres. A held piece may turn in the jaws, which moves its origin up to 15 mm.
PLACED, PUSHED, PUSHED_AT_LEAST = .01, .008, .01
OFF_CENTRE = .15  # Fraction of the image.
GOAL_GAP = .02  # Matt wants pushes away from the pile. The planner aims for more; this is the least we keep.


@lru_cache(maxsize=512)
def _cloud(raw):
    return surface_points(raw)


def _centre(cloud, first, now):
    """Bounding-box centre of the piece at pose ``first``, carried along to pose ``now``."""
    points = cloud @ rotation(first[3:]).T + first[:3]
    local = rotation(first[3:]).T @ ((points.min(0) + points.max(0)) / 2 - first[:3])
    return now[:3] + rotation(now[3:]) @ local


def _picked_up(phase, gripper, piece):
    if missing := {'close', 'lift'} - set(phase):
        return f'no {sorted(missing)[0]} phase'
    closed = np.flatnonzero(phase == 'close')[-1]
    after = np.flatnonzero((phase == 'lift') | (phase == 'hold'))
    after = after[after > closed]
    if not len(after):
        return 'no lift after closing'
    end = after[-1]
    rise = piece[end, 2] - piece[0, 2]
    if rise < RISE:
        return f'the piece ended the lift {rise * 1e3:.0f} mm above its start'
    held = [rotation(gripper[k, 3:]).T @ (piece[k, :3] - gripper[k, :3]) for k in (closed, end)]
    moved = np.linalg.norm(held[1] - held[0])
    return f'the piece moved {moved * 1e3:.0f} mm relative to the gripper during the lift' if moved > LEFT_BEHIND else ''


def _seen(trajectory, phase, poses, target):
    frames = np.flatnonzero(phase == 'view')
    if not len(frames):
        return 'no view phase'
    robot = json.loads((trajectory._robots / f"robot-{trajectory.doc['robot_sha256']}.json").read_bytes())
    # Robot files name their meshes by the recording container's path to the data folder.
    robot['mjcf_source'] = robot['mjcf_source'].replace(CONTAINER_DATA, str(trajectory._robots.parents[1]))
    arm = SimpleNamespace(robot=SimpleNamespace(doc=robot, joints=robot['joints']))
    parts, q = trajectory.pile.part_bytes, trajectory['joint_positions_rad']
    wrist = WristView(arm, Scene(parts, poses[0], trajectory.static_boxes))
    fovy, cloud = float(wrist.model.cam_fovy[wrist.camera]), _cloud(parts[target])
    for k in sorted({*frames[::10], frames[-1]}):
        pixels = wrist.pixels(q[k], poses[k], target)  # Also moves the camera to this frame.
        turn = np.zeros(4)
        wrist.mj.mju_mat2Quat(turn, wrist.data.cam_xmat[wrist.camera])
        at = image_position(np.r_[wrist.data.cam_xpos[wrist.camera], turn], _centre(cloud, poses[0, target], poses[k, target]), fovy)
        if at is None or max(abs(at[0] - .5), abs(at[1] - .5)) > OFF_CENTRE:
            return 'the piece is not centred in the wrist image'
        if pixels < VIEW_PIXELS:
            return f'only {pixels} pixels of the piece are visible'
    return ''


def push_start(trajectory):
    """``(pieces above the target, metres between the goal and the nearest other piece)`` as a push begins.

    The gap runs from the piece's outline, moved to the goal as it lies, to any piece higher than its underside,
    which may be lower at the end. Walls do not count.
    """
    target, goal = trajectory.command['target_index'], trajectory.command['goal_xy']
    poses = trajectory['body_poses_xyz_wxyz']
    scene = Scene(trajectory.pile.part_bytes, np.asarray(poses[0]), [])
    cloud, others = scene.clouds[target], scene.others(target)
    last = _cloud(trajectory.pile.part_bytes[target]) @ rotation(poses[-1, target, 3:]).T + poses[-1, target, :3]
    beside = others[others[:, 2] > min(cloud[:, 2].min(), last[:, 2].min()) + .0015]
    gap = cKDTree(beside[:, :2]).query(cloud[::3, :2] - scene.centre(target)[:2] + goal)[0].min() if len(beside) else np.inf
    return covered(scene, target), float(gap)


def problem(trajectory):
    """Why this recording is not an example of its command, or an empty string."""
    command, target, goal = (trajectory.command[k] for k in ('phrase', 'target_index', 'goal_xy'))
    phase = trajectory['tick_phase'][np.minimum(trajectory.observation_ticks, len(trajectory['tick_phase']) - 1)]
    poses = trajectory['body_poses_xyz_wxyz']
    piece = poses[:, target]
    if command == 'view':
        return _seen(trajectory, phase, poses, target)
    if command in ('grasp', 'place'):
        if why := _picked_up(phase, trajectory['arm_poses_xyz_wxyz'][:, GRIPPER], piece):
            return why
    if command == 'place':
        error = np.linalg.norm(resting_centre(trajectory.pile.part_bytes[target], piece[-1])[:2] - goal)
        if error > PLACED:
            return f'the piece ended {error * 1e3:.1f} mm from the goal'
        ways = np.delete(carried_along(trajectory['arm_poses_xyz_wxyz'][:, GRIPPER], poses, target), target)
        return f'another piece was carried along for {ways.max() * 1e3:.0f} mm' if ways.max(initial=0.) > CARRIED_ALONG else ''
    if command == 'push':
        cloud = _cloud(trajectory.pile.part_bytes[target])
        first, last = (_centre(cloud, piece[0], pose)[:2] for pose in (piece[0], piece[-1]))
        error, moved = np.linalg.norm(last - goal), np.linalg.norm(last - first)
        if error > PUSHED:
            return f'the piece ended {error * 1e3:.1f} mm from the goal'
        if moved < PUSHED_AT_LEAST:
            return f'the piece moved only {moved * 1e3:.1f} mm'
        above, gap = push_start(trajectory)
        if above:
            return f'{above} other piece{"s" * (above > 1)} lay on the pushed piece at the start'
        return f'the goal is {gap * 1e3:.1f} mm from another piece' if gap < GOAL_GAP else ''
    return ''
