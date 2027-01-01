"""Does the hand hold a second piece? For grasps in which another piece comes up with the told one.

CLAMPED: a finger touches it at some moment of the lift. RIDES: it lies on the told piece or is hooked to it and no part of the arm touches it. The engine says so, set up again from the saved state at several moments of the lift and stepped once.
A lesson that clamps two pieces is refused, one on which another piece rides is kept: it cannot be lifted alone (coordinator, 1 January)."""
import json
from pathlib import Path

import numpy as np

import elsewhere
from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT, build_world
from so101.pile_state import load_pile

ALONG, LIFTED, LOOKS, TICKS, TRUSTED = .020, .005, 12, 3, .7  # Metres that another piece ends higher than at the start of the answer; metres that the told one has risen where the looks begin; looks at the lift, and ticks of each; share of looks at which the arm must be seen to touch the told piece, which it holds throughout: with fewer a touch of another one could be missed too.


def carried(motion, tick, target, place=False):
    """``(frame of the start, last frame with the told piece in the hand, pieces that come up with it)``.

    A grasp ends with the piece in the hand. In a place the piece is carried from its first rise until it is down to 5 mm over where it ends, and a piece counts that comes up at any time of it."""
    poses = motion['body_poses_xyz_wxyz'][..., 2].astype(float)
    start, last = int(np.searchsorted(motion['time_s'], tick * DT - 1e-6)), len(poses) - 1
    up = poses[-1] - poses[start]
    if place:
        high = np.flatnonzero(poses[start:, target] > max(poses[start, target], poses[-1, target]) + LIFTED)
        if not len(high):
            return start, last, []
        last = start + int(high[-1])
        up = poses[start + int(high[0]):last + 1].max(0) - poses[start]
    return start, last, [int(k) for k in np.flatnonzero(up > ALONG) if k != target]


def set_down_too(motion, tick, target):
    """Pieces that come down at the goal together with the told one in a place: from its highest moment on they go the same way within 30 mm and end over 15 mm lower. One that falls off on the way is not among them."""
    ways = motion['body_poses_xyz_wxyz'][int(np.searchsorted(motion['time_s'], tick * DT - 1e-6)):, :, :3].astype(float)
    ways = ways[int(ways[:, target, 2].argmax()):]
    ways = ways - ways[0]
    down, apart = -ways[-1][:, 2], np.linalg.norm(ways - ways[:, [target]], axis=2).max(0)
    return [int(k) for k in np.flatnonzero((apart < .030) & (down > .015)) if k != target and down[target] > .015]


def brings_another(folder):
    """Whether a place sets another piece down at the goal too: refused even if that piece only rides (coordinator, 1 January)."""
    doc = json.loads((Path(folder) / 'trajectory.json').read_text())
    if doc['command']['phrase'] != 'place':
        return False
    with np.load(Path(folder) / 'motion.npz') as motion:
        return bool(set_down_too(motion, doc['correction']['decision_tick'], doc['command']['target_index']))


def study(arm, folder, piles):
    """``dict(along, clamped, told)``: pieces that come up too; those of them that the arm touches; share of looks at which it touches the told piece, which tells whether the looks can be trusted."""
    folder = Path(folder)
    doc = json.loads((folder / 'trajectory.json').read_text())
    target = doc['command']['target_index']
    with np.load(folder / 'motion.npz') as file:
        motion = {key: file[key] for key in ('time_s', 'body_poses_xyz_wxyz', 'tick_joint_positions_rad', 'requested_joint_targets_rad')}
    start, last, others = carried(motion, doc['correction']['decision_tick'], target, doc['command']['phrase'] == 'place')
    if not others:
        return dict(along=[], clamped=[], told=None)
    pile, heights = load_pile(Path(piles) / doc['pile_id']), motion['body_poses_xyz_wxyz'][:last + 1, target, 2].astype(float)
    risen = np.flatnonzero(heights[start:] - heights[start] > LIFTED) + start
    if not len(risen):
        return dict(along=others, clamped=others, told=0., gap_mm=0.)
    frames, touched, told = np.unique(np.linspace(risen[0], len(heights) - 1, LOOKS).round().astype(int)), set(), 0
    for frame in frames:
        tick = min(len(motion['tick_joint_positions_rad']) - 1, round(float(motion['time_s'][frame]) / DT))
        joints = motion['tick_joint_positions_rad'][tick].astype(float)
        scene = planner.Scene(pile.part_bytes, motion['body_poses_xyz_wxyz'][frame].astype(float), [tuple(wall) for wall in doc['static_boxes']])
        world = build_world(elsewhere.posed(arm, joints).robot, scene.parts, scene.poses, scene.walls)  # Not bit for bit: that takes minutes for a pile in motion, and a rounding step moves no contact.
        order = motion['requested_joint_targets_rad'][min(tick, len(motion['requested_joint_targets_rad']) - 1)].astype(float)
        gravity, stiffness = world.arm_gravity_torque(order.tolist())
        order[:5] += np.asarray(gravity[:5]) / stiffness  # As in ``Recorder.tick``.
        world.control(order.tolist())
        now = set()
        for _ in range(TICKS):
            world.step(1)
            now |= set(grasping.arm_touches(world))
        touched |= now
        told += target in now
    late = np.linspace(len(heights) * .8, last, 3).astype(int) if doc['command']['phrase'] == 'grasp' else frames[::3]
    gap = finger_gap(arm, pile, motion['body_poses_xyz_wxyz'][late].astype(float), [motion['tick_joint_positions_rad'][min(len(motion['tick_joint_positions_rad']) - 1, round(float(motion['time_s'][frame]) / DT))].astype(float) for frame in late], others)
    return dict(along=others, clamped=[piece for piece in others if piece in touched], told=told / len(frames), gap_mm=round(gap * 1e3, 2))


def finger_gap(arm, pile, poses, joints, pieces):
    """Metres between a finger and the nearest of ``pieces``, from the shapes alone; negative where they overlap. In a copy of this process, as a camera model leaves much memory behind."""
    def ask(view):
        import mujoco  # Optional simulation dependency.
        model, data = view.model, view.data
        bodies = {model.body(f'piece{piece}').id for piece in pieces}
        fingers = [g for g in range(model.ngeom) if model.body(int(model.geom_bodyid[g])).name.startswith(('gripper', 'moving_jaw'))]
        theirs, least = [g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies], 1.
        for pose, q in zip(poses, joints):
            data.qpos[view.joints] = q
            data.mocap_pos[view.mocap], data.mocap_quat[view.mocap] = pose[:, :3], pose[:, 3:]
            mujoco.mj_fwdPosition(model, data)
            least = min(least, *(mujoco.mj_geomDistance(model, data, f, g, .05, None) for f in fingers for g in theirs))
        return json.dumps(float(least))
    return json.loads(planner.WristViewAside(arm, planner.Scene(pile.part_bytes, poses[-1], [])).answer(ask))


def verdict(row):
    """``alone``, ``clamped``, ``rides`` or ``unknown``; the last counts as clamped. ``rides`` needs both: no contact in the engine, and a gap between the shapes."""
    if not row['along']:
        return 'alone'
    return 'clamped' if row['clamped'] else 'rides' if row['told'] >= TRUSTED and row['gap_mm'] > 0 else 'unknown'
