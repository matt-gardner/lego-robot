"""Whether a recording did what it was told, judged from its saved motion alone.

The recorder decides ``success`` while it runs. This is a second opinion that ignores
that flag, so a gap in the recorder's checks does not put bad examples into training.
It has no contact forces: it cannot tell a pinched piece from a pushed one.
"""
from functools import lru_cache
import json
from types import SimpleNamespace

import numpy as np

from so101.arm_planner import VIEW_PIXELS, Scene, WristView, image_position, rotation, surface_points

CONTAINER_DATA = '/mnt/dockyard/lego-robot-data'
GRIPPER = 4  # Row of the gripper in ``arm_poses_xyz_wxyz``.
RISE, LEFT_BEHIND = .01, .02  # Metres. A held piece may turn in the jaws, which moves its origin up to 15 mm.
PLACED, PUSHED, PUSHED_AT_LEAST = .01, .008, .01
OFF_CENTRE = .15  # Fraction of the image.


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
        error = np.linalg.norm(piece[-1, :2] - goal)
        return f'the piece ended {error * 1e3:.1f} mm from the goal' if error > PLACED else ''
    if command == 'push':
        cloud = _cloud(trajectory.pile.part_bytes[target])
        first, last = (_centre(cloud, piece[0], pose)[:2] for pose in (piece[0], piece[-1]))
        error, moved = np.linalg.norm(last - goal), np.linalg.norm(last - first)
        if error > PUSHED:
            return f'the piece ended {error * 1e3:.1f} mm from the goal'
        return f'the piece moved only {moved * 1e3:.1f} mm' if moved < PUSHED_AT_LEAST else ''
    return ''
