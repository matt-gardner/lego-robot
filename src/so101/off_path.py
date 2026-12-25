"""Derived training examples: the arm stands beside its recorded path and comes back to it.

In a recording the arm is always where it should be, so continuing the motion predicts it and the policy never
learns to look whether it is off. Here one recorded window is changed: the hand is moved 1 to 4 cm away, with
the same joint shift in the four measured states and applied targets the policy sees, in the arm that the
camera shows and in the box of the piece. The targets then lead smoothly back onto the recorded path.

No physics is run, so this holds only in free space. A window qualifies when the whole way back lies in an
approach, before the jaws close or a stroke begins, and neither arm nor camera comes near a piece, a wall, the
table or the robot's base. Everything after the way back is the recording itself.

Such an example is never saved, never used for validation, and marked as derived wherever it is counted.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from so101.arm_planner import TABLE_Z, Arm, Camera, Scene, rotation

HISTORY, HORIZON, FPS = 4, 50, 30
FREE = ('settle', 'approach', 'descend')  # The hand carries nothing and touches nothing.
STILL = .6  # Seconds at the start in which a recording waits for the pile to settle.
BEFORE_CONTACT = .2  # Seconds between the end of the way back and the next phase.
NEAR, FAR = .01, .04  # Metres.
FASTEST = .07  # Metres per second that the way back may add.
SHORTEST, LONGEST = .7, 1.5  # Seconds for the way back.
MOST_ROLL = math.radians(10)
ON_PATH = .002  # A remaining shift this small is as clear as the recorded motion was.
OVER_TABLE = .002
FROM_BASE = .10  # Metres between the hand and the pan axis.
JOINT_ROOM = .02
REASONS = ('not in free space', 'way back too short before contact', 'joint range', 'no such pose', 'too near the base',
           'into the table', 'arm would hit a piece or wall', 'camera would hit a piece or wall')


def turn_about(axis, angle):
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


class RobotGeometry(Arm):
    """The recorder's arm shapes and clearance tests without the physics engine, from the robot file alone."""

    def __init__(self, path):
        doc = json.loads(Path(path).read_text())
        reference = doc['fk_reference']
        if any(reference['q']):
            raise ValueError('reference pose is not the zero pose')
        turns, places = [rotation(q) for q in reference['link_wxyz']], np.asarray(reference['link_xyz_m'], float)
        parent = [None, 0, 1, 2, 3, 4]
        self.steps = [(places[i], turns[i]) if up is None else (turns[up].T @ (places[i] - places[up]), turns[up].T @ turns[i]) for i, up in enumerate(parent)]
        joints = {joint.get('name'): joint for joint in ElementTree.fromstring(doc['mjcf_source']).iter('joint') if joint.get('name')}
        own = [joints[joint['name']] for joint in doc['joints']]
        if any(np.any(np.array((joint.get('pos') or '0 0 0').split(), float)) for joint in own):
            raise ValueError('a joint does not turn about its link origin')
        self.axes = [np.array((joint.get('axis') or '0 0 1').split(), float) for joint in own]
        self.limits = np.array([joint['range'] for joint in doc['joints']], float)
        self.site_offset = np.asarray(doc['sites']['grasp']['xyz_m'], float)
        self.world, self.camera, self.hands = self, Camera(doc['mjcf_source']), {}
        self.shapes = self.collision_shapes(doc['description'])
        self.corners = [(link, position + (shapes[0].points if kind == 'mesh' else self.box_corners(shapes[0])) @ turn.T)
                        for link, kind, position, turn, shapes, _ in self.shapes if kind in ('mesh', 'box')]

    @staticmethod
    def box_corners(half):
        return np.stack(np.meshgrid(*np.c_[-half, half], indexing='ij'), -1).reshape(-1, 3)

    def frames(self, q):
        found = []
        for (step, turn), axis, angle in zip(self.steps, self.axes, q, strict=True):
            place, base = found[-1] if found else (np.zeros(3), np.eye(3))
            found.append((place + base @ step, base @ turn @ turn_about(axis, angle)))
        return found

    def arm_fk(self, q):
        places, turns = zip(*self.frames(q))
        return np.c_[np.array(places), np.roll(Rotation.from_matrix(np.array(turns)).as_quat(), 1, axis=1)]

    def hand(self, q):
        place, turn = self.frames(q)[4]
        return place + turn @ self.site_offset

    def lowest(self, frames):
        return min(float((frames[link][0][2] + points @ frames[link][1][2]).min()) for link, points in self.corners if link >= 3)


@dataclass(frozen=True)
class Shift:
    joints: tuple  # Added to every joint, in radians.
    steps: int  # Frames for the way back.
    hand: tuple  # The same shift at the grasp site, in metres.

    def left(self, step):
        """Share of the shift that remains ``step`` frames after the current one. It starts and ends without a jerk."""
        u = np.clip(np.asarray(step, float) / self.steps, 0, 1)
        return 1 - u ** 3 * (10 - 15 * u + 6 * u * u)


@lru_cache(maxsize=2)
def robot_geometry(path):
    return RobotGeometry(path)


def robot_of(trajectory):
    return robot_geometry(str(trajectory._robots / f"robot-{trajectory.doc['robot_sha256']}.json"))


def surroundings(trajectory, frame):
    """Points on every piece and wall. Nothing has been touched yet, so one frame stands for the whole way back."""
    scene = Scene(trajectory.pile.part_bytes, np.asarray(trajectory['body_poses_xyz_wxyz'][frame]), trajectory.static_boxes)
    return cKDTree(np.vstack([*scene.clouds, *scene.wall_points]))


def room(trajectory, frame):
    """Frames from ``frame`` until the hand has something to do, or 0 where it already does or still waits."""
    phase, time = trajectory['phase'], trajectory['time_s']
    if time[max(frame - HISTORY + 1, 0)] < STILL or any(p not in FREE for p in phase[frame - HISTORY + 1:frame + 1]):
        return 0
    busy = np.flatnonzero(~np.isin(phase[frame:], FREE))
    return int(busy[0]) if len(busy) else len(phase) - frame


def shift_window(trajectory, frame, seed, robot=None):
    """A random ``Shift`` for the window that starts at ``frame``, or the reason why this one cannot have it."""
    robot, rng = robot or robot_of(trajectory), np.random.default_rng(seed)
    free = room(trajectory, frame)
    if not free:
        return None, REASONS[0]
    size = rng.uniform(NEAR, FAR)
    steps = math.ceil(FPS * rng.uniform(max(SHORTEST, 1.875 * size / FASTEST), LONGEST))
    if steps > free - round(BEFORE_CONTACT * FPS):
        return None, REASONS[1]
    way = rng.normal(size=3) * [1, 1, .5]
    wanted = size * way / np.linalg.norm(way)
    joints = trajectory['joint_positions_rad'][frame - HISTORY + 1:frame + HORIZON + 1]
    now, start, change = joints[HISTORY - 1], robot.hand(joints[HISTORY - 1]), np.zeros(6)
    for _ in range(12):  # Pan, lift, elbow and wrist move the hand; the least change that does it.
        miss = start + wanted - robot.hand(now + change)
        slopes = np.stack([(robot.hand(now + change + 1e-5 * np.eye(6)[j]) - robot.hand(now + change)) / 1e-5 for j in range(4)], 1)
        change[:4] += np.linalg.lstsq(np.vstack([slopes, .01 * np.eye(4)]), np.r_[miss, np.zeros(4)], rcond=None)[0]
    if np.linalg.norm(start + wanted - robot.hand(now + change)) > .003:
        return None, REASONS[3]
    change[4] = rng.uniform(-MOST_ROLL, MOST_ROLL)
    shift = Shift(tuple(change), steps, tuple(robot.hand(now + change) - start))
    path = shifted(joints, shift)
    targets = trajectory['requested_joint_targets_rad'][trajectory.observation_ticks[frame:frame + HORIZON]] + np.outer(shift.left(np.arange(HORIZON)), change)
    if ((path[:, :5] < robot.limits[:5, 0] + JOINT_ROOM) | (path[:, :5] > robot.limits[:5, 1] - JOINT_ROOM)).any() or ((targets[:, :5] < robot.limits[:5, 0]) | (targets[:, :5] > robot.limits[:5, 1])).any():
        return None, REASONS[2]
    tree = surroundings(trajectory, frame)
    off = [k for k in range(len(path)) if shift.left(k - HISTORY + 1) * size > ON_PATH]
    for k in sorted({*off[::3], off[-1]}):
        frames = robot.frames(path[k])
        if np.hypot(*(frames[4][0] + frames[4][1] @ robot.site_offset)[:2]) < FROM_BASE:
            return None, REASONS[4]
        if robot.lowest(frames) < TABLE_Z + OVER_TABLE:
            return None, REASONS[5]
        if robot.hits(path[k], tree):
            return None, REASONS[6]
        if not robot.camera_clear([path[k]], tree):
            return None, REASONS[7]
    return shift, None


def moved_hand(robot, q, wanted):
    """Change of the first four joints that moves the hand by ``wanted`` metres with the least motion, or None."""
    start, change = robot.hand(q), np.zeros(6)
    for _ in range(12):
        miss = start + wanted - robot.hand(q + change)
        slopes = np.stack([(robot.hand(q + change + 1e-5 * np.eye(6)[j]) - robot.hand(q + change)) / 1e-5 for j in range(4)], 1)
        change[:4] += np.linalg.lstsq(np.vstack([slopes, .01 * np.eye(4)]), np.r_[miss, np.zeros(4)], rcond=None)[0]
    return change if np.linalg.norm(start + wanted - robot.hand(q + change)) <= .001 else None


def beside_path(trajectory, frame, size, seed, frames=15, tries=24, robot=None):
    """Six joint offsets that put the hand ``size`` metres beside the recording at ``frame``, or the reason why not.

    For starting a policy slightly wrong: the offset grows over the ``frames`` before, which must stay in free space
    and clear of everything. The first of ``tries`` random directions that does is taken.
    """
    robot, rng = robot or robot_of(trajectory), np.random.default_rng(seed)
    if frame < frames or any(phase not in FREE for phase in trajectory['phase'][frame - frames:frame + 1]):
        return None, REASONS[0]
    rows, tree, why = trajectory['joint_positions_rad'][frame - frames:frame + 1], surroundings(trajectory, frame), None
    for _ in range(tries):
        way = rng.normal(size=3) * [1, 1, .5]
        change = moved_hand(robot, rows[-1], size * way / np.linalg.norm(way))
        if change is None:
            why = why or REASONS[3]
            continue
        path = rows + np.outer(np.linspace(0, 1, len(rows)), change)
        if ((path[:, :5] < robot.limits[:5, 0] + JOINT_ROOM) | (path[:, :5] > robot.limits[:5, 1] - JOINT_ROOM)).any():
            why = why or REASONS[2]
            continue
        for q in path[::-3]:
            frame_now = robot.frames(q)
            bad = (REASONS[4] if np.hypot(*(frame_now[4][0] + frame_now[4][1] @ robot.site_offset)[:2]) < FROM_BASE else
                   REASONS[5] if robot.lowest(frame_now) < TABLE_Z + OVER_TABLE else
                   REASONS[6] if robot.hits(q, tree) else REASONS[7] if not robot.camera_clear([q], tree) else None)
            if bad:
                why = why or bad
                break
        else:
            return change, None
    return None, why


def shifted(joints, shift):
    """Joint rows of a window, its history first, with the shift applied."""
    return np.asarray(joints, float) + np.outer(shift.left(np.arange(len(joints)) - HISTORY + 1), shift.joints)
