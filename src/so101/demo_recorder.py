"""Execute one planned command in the physics engine, record it, and test whether it worked.

The outcome is measured during the recording itself. ``record`` returns the
trajectory document and channels for ``save_trajectory``; it writes nothing.
"""
from collections import Counter, deque
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import zipfile

import numpy as np
from scipy.spatial import cKDTree

from so101 import arm_planner as planner
from so101.arm_planner import CLOSED, TABLE_Z, rotation
from so101.trajectory_data import BOX_GOAL

# Every build that recordings were made with, by the checksum of its native library. ``defaults`` is what the build uses
# for settings a recording does not name. Builds stay listed, and their wheels stay in the data folder's ``engine``.
ENGINES = {
    'ca0b69a5dedae1eed54a321e10eb8c156321d976acf3bacc461544941538e042': dict(commit='ec70a6fd', defaults={'LEGOPHYS_STICK_DESAXCE': '30'}),
    '0728273d5749866f45fc11df1e8f5f04d98d6f273795176703864611f0ca79b4': dict(commit='524e0526', defaults={'LEGOPHYS_STICK_DESAXCE': '30', 'LEGOPHYS_REST_REUSE': '0'}),
    '1a5213642243c8cd132dde06c2a1a81cc3159151532f574b2e55feb263574f6c': dict(commit='1ad46b53', defaults={
        'LEGOPHYS_STICK_DESAXCE': '30', 'LEGOPHYS_REST_REUSE': '0', 'LEGOPHYS_STILL_PAIRS': '0', 'LEGOPHYS_REST_LIMIT': '0', 'LEGOPHYS_GRIP_SWEEPS': '1'}),
    '86096885e57b9d6e9737ac98f44b9d4172bcbdf16430f777e64787488708911d': dict(commit='744b467d', defaults={
        'LEGOPHYS_STICK_DESAXCE': '30', 'LEGOPHYS_REST_REUSE': '0', 'LEGOPHYS_STILL_PAIRS': '0', 'LEGOPHYS_REST_LIMIT': '0', 'LEGOPHYS_GRIP_SWEEPS': '1', 'LEGOPHYS_GRIP_TOL': '0'}),
    '51baca86947c6c8f3d20f200419da453187bb405010b63c70a4e6e29bb72e306': dict(commit='59d9ecd1', defaults={
        'LEGOPHYS_STICK_DESAXCE': '30', 'LEGOPHYS_REST_REUSE': '0', 'LEGOPHYS_STILL_PAIRS': '0', 'LEGOPHYS_REST_LIMIT': '0', 'LEGOPHYS_GRIP_SWEEPS': '1', 'LEGOPHYS_GRIP_TOL': '0',
        'LEGOPHYS_FAST_ROWS': '0', 'LEGOPHYS_GRIP_LOCAL': '1', 'LEGOPHYS_GRIP_SETTLED': '1e-6'}),
    'eafafe704b6f668a344ec7df6744e6c0a403556c5fc5d0f6ab88fc1ab3f2689f': dict(commit='b608c81b', defaults={
        'LEGOPHYS_STICK_DESAXCE': '30', 'LEGOPHYS_REST_REUSE': '0', 'LEGOPHYS_STILL_PAIRS': '0', 'LEGOPHYS_REST_LIMIT': '0', 'LEGOPHYS_GRIP_SWEEPS': '1', 'LEGOPHYS_GRIP_TOL': '0',
        'LEGOPHYS_FAST_ROWS': '0', 'LEGOPHYS_GRIP_LOCAL': '1', 'LEGOPHYS_GRIP_SETTLED': '1e-6', 'LEGOPHYS_STICK_FILTER': '0'}),
    '6f7ac2a91659c7f5c943439bab183548910f0f1c56bc33b64f00c4c6ae8fedf1': dict(commit='c1204b13', defaults={
        'LEGOPHYS_STICK_DESAXCE': '30', 'LEGOPHYS_REST_REUSE': '0', 'LEGOPHYS_STILL_PAIRS': '0', 'LEGOPHYS_REST_LIMIT': '0', 'LEGOPHYS_GRIP_SWEEPS': '1', 'LEGOPHYS_GRIP_TOL': '0',
        'LEGOPHYS_FAST_ROWS': '0', 'LEGOPHYS_GRIP_LOCAL': '1', 'LEGOPHYS_GRIP_SETTLED': '1e-6'}),
    '2365ee9cf339b80a920001e7f9841b5809eadf03328afb22d812793cda076960': dict(commit='2613fbd9', defaults={}),
    '3b4176af7d51086c387ac938f50bc87a35b082c0f6f3fb60261b3506b93fd5b9': dict(commit='96bd3280', defaults={}),
    'f6164ab7edd425a379d917fa009eeccc39532d7e05b83bc8e81cb709847baf9e': dict(commit='c8403e0e', defaults={}),
    'ecd413594fab933a8d2e79cd3e456f816a2da74074f2b5479681304f64a5cdf0': dict(commit='a9ed2942', defaults={}),
}
ENGINE_SHA256 = 'f6164ab7edd425a379d917fa009eeccc39532d7e05b83bc8e81cb709847baf9e'  # The build for new recordings.
ENGINE_SETTINGS = {'LEGOPHYS_PROFILE': 'exact'}
# What the builds before the real-time step (those with ``defaults``) ran with.
OLD_SETTINGS = {'LEGOPHYS_PROFILE': 'exact', 'LEGOPHYS_STICK_R1': '1', 'LEGOPHYS_STICK_DESAXCE': '0', 'LEGOPHYS_REST_REUSE': '1',
                   'LEGOPHYS_STILL_PAIRS': '1', 'LEGOPHYS_REST_LIMIT': '1e-3', 'LEGOPHYS_GRIP_SWEEPS': '1', 'LEGOPHYS_GRIP_TOL': '1e-3',
                   'LEGOPHYS_FAST_ROWS': '1', 'LEGOPHYS_GRIP_LOCAL': '64', 'LEGOPHYS_GRIP_SETTLED': '1e-2', 'LEGOPHYS_STICK_FILTER': '1'}
# One friction cone and one contact search per tick: close to real time, but other motions than the builds before. The play page runs it.
REALTIME_ENGINE = dict(native_sha256='ecd413594fab933a8d2e79cd3e456f816a2da74074f2b5479681304f64a5cdf0', settings={'LEGOPHYS_PROFILE': 'exact'})
DT, FPS = .002, 30
NEAR_TABLE = .004  # Metres over the table from which a piece coming down is asked for contact with it: listing all contacts of a large pile takes 10 ms a tick.
HELD_SHARE = .5  # Share of the hold in which each jaw must press on the piece.
LIES = .9  # A piece lies where the table and pieces that were not lifted carry at least this share of its weight.
GOAL_MM = 10  # How far from its goal a placed piece may lie.
CAMERA_OVERLAP_MM = 1  # The camera's lens and board may go this far into a piece.
PUSH_STROKES = 6
PUSH_DONE = .006  # Metres from the goal at which a push ends; up to 8 mm count as success.
SLIDE_SPEED, SLIDE_RAMP, SHIFT_SPEED = .03, .06, .04  # Metres a second, squared for the ramp.
JOINT_SPEED = math.pi  # Radians a second that an arm joint is told to turn at most: the greatest in ordinary recordings of grasps. It then trails by 18 degrees.
BEHIND_DEG = 20.  # Degrees behind its order at which an arm joint is not merely trailing but held up.
GET_CLEAR, OTHER_SIDE = .01, .7  # Metres in which a hand that begins a stroke against the arm itself must get away from it, and radians by which it must be turned otherwise after it met the arm.
LEASH = .03  # Farthest that the jaws' target runs ahead of them. Joint friction takes 5 to 9 mm, and more to start from rest.
SCRAPE_LEASH = .01  # While the hand scrapes along the table.
STEER_DT, TURN_RATE, FACE_RATE = .02, 1.5, .6  # Seconds between corrections; radians a second for the way and for the hand.
SLID_OFF = .012  # With its middle this far beside the jaws' middle, a piece no longer rests on their broad side of 20 mm.
SINK_SPEED = .04  # Metres a second at which a hand too high for its stroke comes down while it sets off.
SLID_PAST = .012  # Metres that the hand may go farther than the piece it pushes. A piece that turns lets it go some way.
FALLEN = .003  # Metres that a piece may lie lower than when its first stroke was planned, before that is planned again.
CLIMBED = .0035  # Metres above its order at which the hand is riding up on the piece. In strokes that arrive it is 0.5 mm in the middle and 1.6 mm for 90 %.
STUCK_WAY = .03  # The piece must follow the jaws by a fifth of this.
CARRIED_MM = 25  # A piece may shift this far in the hand while lifted. Good grasps shifted up to 15 mm, lost pieces 60 or more.
SETTLE_LIMIT, ATTEMPT_LIMIT = 900., 3600.  # Physics seconds. Slow bursts usually pass, so these only stop the worst scenes.


class Failed(RuntimeError):
    """The motion ran but the command did not succeed."""


class EngineSettings(Exception):
    """This process already runs another engine build, or the same one with other settings."""


def engine(recorded=None, wheels=None):
    """Import the engine build and settings of ``recorded``, a recording's ``engine`` entry, or those for new recordings.

    Builds move the arm differently, so a recording only reproduces in its own. A build that is not the installed
    one is unpacked from the folder ``wheels``. The first call decides for the life of the process: asking for
    another build or other settings later is an error. Without ``recorded`` a later call accepts what is in use.
    """
    if recorded is None and engine.active:
        checksum, wanted = engine.active
    else:
        checksum, settings = (recorded['native_sha256'], recorded['settings']) if recorded else (ENGINE_SHA256, ENGINE_SETTINGS)
        if checksum not in ENGINES:
            raise RuntimeError(f'unknown physics engine {checksum}')
        wanted = ENGINES[checksum]['defaults'] | settings
    if 'legophys' not in sys.modules:
        _find_build(checksum, wheels)
        os.environ.update(wanted)
    import legophys

    in_use = _checksum(Path(legophys._native.__file__).read_bytes())
    if in_use != checksum:
        raise EngineSettings(f'engine {checksum[:12]} is needed, but this process uses {in_use[:12]}; start another process')
    reported = dict(item.split('=', 1) for item in legophys.CONFIG.split() if '=' in item)
    for name, value in wanted.items():
        in_use = {os.environ.get(name), reported.get(name.removeprefix('LEGOPHYS_').replace('PROFILE', 'profile'))}
        if in_use != {value}:
            raise EngineSettings(f'{name}={value} is needed, but this process uses {in_use}; start another process')
    engine.active = checksum, wanted
    return legophys


def _checksum(content):
    return hashlib.sha256(content).hexdigest()


def _find_build(checksum, wheels):
    """Make ``import legophys`` find the build whose native library has this checksum."""
    installed = importlib.util.find_spec('legophys')
    if installed and any(_checksum(path.read_bytes()) == checksum for path in Path(installed.origin).parent.glob('_native*')):
        return
    for wheel in (path for folder in (wheels, Path(wheels).resolve().parents[1] / 'results/physics-audit/wheels') for path in sorted(Path(folder).rglob('*.whl'))) if wheels else ():  # New builds lie there first.
        with zipfile.ZipFile(wheel) as archive:
            if not any(name.startswith('legophys/_native') and _checksum(archive.read(name)) == checksum for name in archive.namelist()):
                continue
            unpacked = Path(tempfile.gettempdir()) / f'legophys-{checksum}'
            if not unpacked.is_dir():
                partial = tempfile.mkdtemp(prefix='legophys-')
                archive.extractall(partial)
                try:
                    os.rename(partial, unpacked)
                except OSError:  # Another process was faster.
                    shutil.rmtree(partial)
            sys.path.insert(0, str(unpacked))
            importlib.invalidate_caches()
            return
    raise RuntimeError(f"physics engine {checksum} is neither installed nor in {wheels}; build legophys from commit {ENGINES[checksum]['commit']}")


engine.active = None


_STARTS = {}  # Of ``build_world``: the last pile's.


def build_world(robot, parts, poses, walls, saved=False):
    """Arm, walls and pile at rest, plus poses that rebuild it bit for bit.

    With ``saved`` the poses were read from such a world, and exactly they come back. About one recording in thirty has
    a piece for which that takes a start one rounding step away, because the engine never settled on a fixed point.
    """
    legophys = engine()
    description = json.loads(json.dumps(robot.doc['description']))
    description['dt'] = DT
    description['fixed'] += [dict(kind='box', pose=dict(quat=q, xyz=c), size=h, vertices=[]) for c, h, q in walls]
    description = json.dumps(description, allow_nan=False)

    def build(parts, poses):
        world = legophys.World.from_compiled(robot.doc['mjcf_source'], description)
        for raw, pose in zip(parts, np.asarray(poses).tolist(), strict=True):
            world.add_catalog_part(raw.decode(), pose[:3], pose[3:])
        return world, np.asarray(world.poses(), float)

    if saved:
        poses = np.asarray(poses, float)
        key = hash(b''.join(parts)), poses.tobytes()
        if key in _STARTS:  # The same pile again, as for many hands at it: the search below gives the same every time.
            return build(parts, _STARTS[key])[0]
        world, actual = build(parts, poses)
        starts = poses.copy()
        for i in np.flatnonzero((actual != poses).any(1)):
            for steps in sorted(itertools.product((0, 1, -1, 2, -2), repeat=4), key=lambda steps: sum(map(abs, steps))):
                starts[i, 3:] = poses[i, 3:] + np.array(steps) * np.spacing(np.abs(poses[i, 3:]))
                if np.array_equal(build(parts[i:i + 1], starts[i:i + 1])[1][0], poses[i]):
                    break
            else:
                starts[i] = poses[i]
        _STARTS.clear()
        _STARTS[key] = starts
        return world if np.array_equal(starts, poses) else build(parts, starts)[0]
    for _ in range(8):  # The engine renormalizes quaternions, which can move the last bit; settle on a fixed point.
        world, actual = build(parts, poses)
        if np.array_equal(actual, poses):
            return world
        poses = actual
    return world


class Recorder:
    """Drives the arm with smooth joint motions and logs every control tick."""
    rest_of_motion = ()  # What the motion before still lacks to its end, tick by tick, while the next one is under way already. States kept by older code have none.

    lay = None  # Height of the target's origin where it last lay, as ``note_rest`` found it. None, as for recordings: where it was at the start.

    def note_rest(self):
        """Remember the target's height if it lies there: the table and pieces that were not lifted carry it, and no arm link is on it.

        A piece that fell lower is lifted from there, one that was pushed up a slope and let go from up there.
        """
        if not self.touching:
            links, share = self.carriers()
            if not links and share >= LIES:
                self.lay = float(self.world.poses()[self.target][2])

    def __init__(self, world, target, command):
        self.world, self.target, self.command, self.phase = world, target, command, 'settle'
        self.request = np.asarray(world.joints(), float)
        self.requested, self.applied, self.tick_phase, self.step_seconds, self.spent = [], [], [], [], 0.
        self.q, self.dq = [world.joints()], [world.joint_velocities()]
        self.observations = []
        self.touching, self.touched_piece, self.touched_target, self.pinched = set(), 0, 0, 0
        self.start = world.poses()
        self.new_hold()
        self.support = deque(maxlen=round(.9 / DT))
        world.configure_impulse_ledger()
        self._observe()

    def _observe(self):
        tick = len(self.requested)
        if tick * DT >= len(self.observations) / FPS - 1e-9:
            self.observations.append((tick * DT, self.phase, self.q[-1], self.world.arm_poses(), self.world.poses()))

    def _contacts(self):
        """``(contacts, gravity)`` of the target in the last tick: ``(kind, id, impulse, normal impulse)`` on it from each neighbour, and its own weight's impulse."""
        me = self.target + 1
        if hasattr(self.world, 'last_contact_impulses'):  # From engine 0.6.21 on, and far quicker.
            rows, gravity = self.world.last_contact_impulses(me) or ((), (0., 0., 0.))
            return [(kind, body, *((-1 if first else 1) * np.asarray(v) for v in impulses)) for first, kind, body, *impulses in rows], np.asarray(gravity)
        last, found = self.world.impulse_ledger(body_id=me)['last_native_interval'], []
        for row in last['pairs']:
            for mine, other, sign in (('a', 'b', -1), ('b', 'a', 1)):
                if row[mine]['kind'] == 'pile' and row[mine].get('body_id') == me:
                    kind = row[other]['kind']
                    found.append((kind, row[other].get('link_id' if kind == 'arm' else 'body_id'),
                                  *(sign * np.asarray(row[name]) for name in ('impulse_on_b_world_ns', 'normal_impulse_on_b_world_ns'))))
        return found, sum((np.asarray(row['impulse_world_ns']) for row in last['gravity']), np.zeros(3))

    def new_hold(self):
        """Forget what earlier ``hold`` ticks measured."""
        self.gripped, self.held_ticks, self.supported, self.least_rise = Counter(), 0, 0, math.inf

    def carriers(self):
        """Arm links pressing on the target in the last tick, and the share of its weight that the pile or table carries.

        Forces show this where ``current_contacts`` cannot: that lists overlapping pieces only, and a piece at rest
        usually keeps a hair of clearance. A piece riding on the held one, or lifted along with it, is no support.
        """
        poses, links, up = self.world.poses(), set(), 0.
        contacts, gravity = self._contacts()
        for kind, body, impulse, normal in contacts:
            if kind == 'arm':
                if np.any(normal):
                    links.add(body)
            elif kind == 'static' or poses[body - 1][2] - self.start[body - 1][2] < .01:
                up += impulse[2]
        weight = -gravity[2]
        return links, up / weight if weight else math.inf

    def _measure(self):
        contacts = [(int(link), int(body)) for link, body, *_ in self.world.current_arm_contacts()]
        self.touching = {link for link, body in contacts if body == self.target + 1}
        self.touched_target += bool(self.touching)
        self.touched_piece += self.phase != 'settle' and any(body > 0 for _, body in contacts)
        if self.command == 'push' and {4, 5} <= self.touching:
            # Two closed jaws may press one face together; a pinch needs opposing forces.
            force = {4: np.zeros(3), 5: np.zeros(3)}
            for kind, link, _, impulse in self._contacts()[0]:
                if kind == 'arm' and link in force:
                    force[link] = force[link] + impulse
            a, b = (np.linalg.norm(force[link]) for link in (4, 5))
            self.pinched += min(a, b) > 1e-7 and force[4] @ force[5] < -.3 * a * b
        if self.phase == 'hold':
            jaws, resting = self.carriers()
            self.gripped.update(jaws)
            self.supported += resting > .1
            self.held_ticks += 1
            self.least_rise = min(self.least_rise, self.world.poses()[self.target][2] - (self.start[self.target][2] if self.lay is None else self.lay))
        if self.command == 'place' and self.phase == 'rest':
            self.support.append(sum(impulse[2] for kind, _, impulse, _ in self._contacts()[0] if kind == 'static'))

    def tick(self):
        order = self.request + self.rest_of_motion.popleft() if self.rest_of_motion else self.request
        gravity, stiffness = self.world.arm_gravity_torque(order.tolist())
        applied = order.copy()
        applied[:5] += np.asarray(gravity[:5]) / stiffness  # Servos sag without this lead.
        self.world.control(applied.tolist())
        started = time.perf_counter()
        self.world.step(1)
        self.step_seconds.append(time.perf_counter() - started)
        self.spent += self.step_seconds[-1]
        self.requested.append(order.copy())
        self.applied.append(applied)
        self.tick_phase.append(self.phase)
        self.q.append(self.world.joints())
        self.dq.append(self.world.joint_velocities())
        self._measure()
        self._observe()
        if self.spent > (SETTLE_LIMIT if self.phase == 'settle' else ATTEMPT_LIMIT):
            raise Failed(f'simulation too slow: {self.spent:.0f} s for {len(self.step_seconds)} ticks, stopped in {self.phase}')

    def behind(self, since=0):
        """Degrees that an arm joint was behind its order at most, from tick ``since`` on. A joint in motion trails by about a tenth of its speed; one that is held up falls far behind."""
        if len(self.applied) <= since:
            return 0.
        orders, joints = np.asarray(self.applied[since:], float), np.asarray(self.q[since + 1:since + 1 + len(self.applied) - since], float)
        return float(np.degrees(np.abs(orders - joints)[:, :5].max()))

    def hold(self, seconds):
        for _ in range(round(seconds / DT)):
            self.tick()

    def move(self, waypoints, seconds, stop=None, run_on=0.):
        """Minimum-jerk motion through joint waypoints; returns True if ``stop()`` ended it.

        The last ``run_on`` seconds of it are left to be carried out during the next motion, so that the hand does not stand still between the two.
        """
        points = np.vstack([self.request, *waypoints])
        legs = np.linalg.norm(np.diff(points, axis=0), axis=1)
        length = np.r_[0., np.cumsum(legs)]
        if length[-1]:  # Longer than asked for if a joint could not follow otherwise.
            steepest = (np.abs(np.diff(points, axis=0))[:, :5].max(1) / np.maximum(legs, 1e-9)).max()
            seconds = max(seconds, 1.875 * length[-1] * steepest / JOINT_SPEED)
        count = round(seconds / DT)
        self.rest_of_motion = deque(self.rest_of_motion)
        for i in range(1, count + 1):
            u = i / count
            along = length[-1] * u ** 3 * (10 - 15 * u + 6 * u * u)
            at = np.array([np.interp(along, length, column) for column in points.T]) if length[-1] else points[-1]
            if i > count - round(run_on / DT) and not stop:
                self.rest_of_motion.append(at - points[-1])
                continue
            self.request = at
            self.tick()
            if stop and stop():
                return True
        self.request = points[-1].copy()
        return False

    def settle_at(self, target, seconds=.3, rounds=2):
        """Lead the command by the remaining joint error; servo friction otherwise stops the arm millimetres short."""
        for _ in range(rounds):
            error = np.clip(np.asarray(target)[:5] - np.asarray(self.world.joints())[:5], -.03, .03)
            self.move([np.r_[self.request[:5] + error, self.request[5]]], seconds)

    def channels(self):
        time, phase, q, arm, bodies = zip(*self.observations)
        return dict(time_s=np.asarray(time), phase=np.asarray(phase), joint_positions_rad=np.asarray(q, float), arm_poses_xyz_wxyz=np.asarray(arm, float),
                    body_poses_xyz_wxyz=np.asarray(bodies, float), requested_joint_targets_rad=np.asarray(self.requested),
                    applied_joint_targets_rad=np.asarray(self.applied), tick_phase=np.asarray(self.tick_phase),
                    tick_joint_positions_rad=np.asarray(self.q, float), tick_joint_velocities_rad_s=np.asarray(self.dq, float))


class Demonstration:
    strokes, stuck = 0, False  # Of a push: strokes made, and whether it ended because no further one could be planned.
    lifts, ends = 0, ()  # Of a push: times the hand rose between strokes, and why each stroke ended.
    blocked = ()  # Of a push: how the hand was turned each time it met the arm itself.
    lean = 0.  # Of a place: how far the hand leans as it lets go.
    area = None  # Of a place: a circle (x, y, radius) in which the piece may come to rest anywhere, also on others, instead of flat on the table at the goal.

    def __init__(self, arm, scene, command, target, plan, saved=False):
        """``saved`` says that the scene's poses come from a recording and must be restored exactly."""
        self.arm, self.scene, self.plan, self.target, self.command = arm, scene, plan, target, command
        self.world = build_world(arm.robot, scene.parts, scene.poses, scene.walls, saved)
        self.recorder = Recorder(self.world, target, command)
        self.start = np.asarray(self.world.poses(), float)[target]
        self.cloud = planner.surface_points(scene.parts[target])

    @property
    def pose(self):
        return np.asarray(self.world.poses()[self.target], float)

    def points(self):
        return self.cloud @ rotation(self.pose[3:]).T + self.pose[:3]

    def centre(self):
        """The piece's starting bounding-box centre, carried along with the piece."""
        first = self.cloud @ rotation(self.start[3:]).T + self.start[:3]
        local = rotation(self.start[3:]).T @ ((first.min(0) + first.max(0)) / 2 - self.start[:3])
        return self.pose[:3] + rotation(self.pose[3:]) @ local

    def resting_centre(self):
        """The piece's bounding-box centre as it lies now, which a place brings to the goal."""
        return planner.box_centre(self.points())

    def area_error(self):
        """Metres from the middle of the area to the piece's."""
        return float(np.linalg.norm(self.resting_centre()[:2] - self.area[:2]))

    def carried_along(self):
        """Farthest that another piece has come along in the hand with the target, in millimetres."""
        _, _, _, arm, bodies = zip(*self.recorder.observations)
        return float(np.delete(planner.carried_along([links[4] for links in arm], bodies, self.target), self.target).max(initial=0.) * 1e3)

    def tilt(self):
        """Degrees between the piece's starting upper face and straight up."""
        first, now = rotation(self.start[3:]), rotation(self.pose[3:])
        axis = int(np.abs(first[2]).argmax())
        return math.degrees(math.acos(np.clip(np.sign(first[2, axis]) * now[2, axis], -1, 1)))

    def in_hand(self):
        """Piece position in the gripper's frame."""
        gripper = np.asarray(self.world.arm_poses()[4], float)
        return rotation(gripper[3:]).T @ (self.pose[:3] - gripper[:3])

    def run(self):
        self.recorder.request[5] = self.arm.opened if self.command in ('grasp', 'place') else CLOSED
        self.recorder.hold(.5)
        success, report = self.with_camera(*getattr(self, self.command)())
        return success, report | (self.surroundings() if self.command == 'push' else {})

    def other_points(self):
        """Surface points of every other piece where it lies now."""
        now = np.asarray(self.world.poses(), float)
        return [planner.surface_points(raw) @ rotation(pose[3:]).T + pose[:3] for i, (raw, pose) in enumerate(zip(self.scene.parts, now)) if i != self.target]

    def surroundings(self):
        """What a push did around it: room left beside the piece and the farthest any other piece moved. Recorded, never a reason to refuse."""
        now, others = np.asarray(self.world.poses(), float), self.other_points()
        room = cKDTree(np.vstack(others)[:, :2]).query(self.points()[:, :2])[0].min() if others else 1.
        moved = np.delete(np.linalg.norm(now[:, :3] - np.asarray(self.recorder.start, float)[:, :3], axis=1), self.target).max(initial=0.)
        return dict(room_mm=float(room * 1e3), others_moved_mm=float(moved * 1e3), strokes=self.strokes, lifts=self.lifts, ends=self.ends, stuck=self.stuck)

    def camera_overlap(self):
        """Deepest that the camera's lens or board went into a piece so far, in millimetres, at camera frames."""
        _, _, _, arm, bodies = zip(*self.recorder.observations)
        return self.arm.camera.overlap([links[4] for links in arm], bodies, self.scene.parts) * 1e3

    def with_camera(self, success, report):
        """Refuse an otherwise good outcome if the camera passed through a piece: a real arm would have hit it."""
        report = dict(report, camera_overlap_mm=self.camera_overlap(), behind_deg=self.recorder.behind())
        if success and report['camera_overlap_mm'] > CAMERA_OVERLAP_MM:
            return False, dict(report, failure='camera passed through a piece')
        if success and report['behind_deg'] > BEHIND_DEG:
            return False, dict(report, failure='a joint did not follow its order')
        return success, report

    def phase(self, name):
        self.recorder.phase = name
        return self.recorder

    def stand(self, seconds, lesson=0.):
        """Hold still for ``seconds``, or ``lesson`` seconds where a policy is to learn from it: one that sees a hand stand still may do so for ever."""
        self.recorder.hold(lesson if self.arm.lessons else seconds)

    def run_on(self, seconds):
        """How much of a motion may be left for the next one: nothing but in lessons, where the hand shall not stand between them."""
        return seconds if self.arm.lessons else 0.

    def view(self):
        path = self.plan['path']
        self.phase('approach')
        if len(path) > 1:
            self.recorder.move(path[:-1], 2.5)
        self.recorder.move(path[-1:], 1.2 if len(path) > 1 else 3.)
        self.phase('view').hold(1.)
        return self.view_result()

    def view_result(self):
        """Whether the piece stayed centred and visible through the ``view`` phase, and nothing was touched."""
        wrist, centred, pixels = self.plan['wrist'], [], []
        for _, phase, q, _, poses in self.recorder.observations:
            if phase == 'view':
                seen = planner.image_position(self.arm.site(q, 'wrist_cam'), self.centre(), self.plan['fovy'])
                centred.append(1. if seen is None else max(abs(seen[0] - .5), abs(seen[1] - .5)))
                pixels.append((q, np.asarray(poses, float)))
        visible = wrist.fewest_pixels(pixels[::10] + pixels[-1:], self.target)
        report = dict(off_centre=max(centred), visible_pixels=visible, touched_ticks=self.recorder.touched_piece)
        return max(centred) <= .15 and visible >= planner.VIEW_PIXELS and not self.recorder.touched_piece, report

    def pick(self):
        plan = self.plan
        self.phase('approach').move([np.r_[plan['above'], plan['opened']]], 2.5, run_on=self.run_on(.3))
        self.phase('descend').move([np.r_[plan['at'], plan['opened']]], 1.5)
        self.recorder.settle_at(plan['at'])
        lead = self.recorder.request[:5] - plan['at']
        near = min(plan['opened'], plan['meets'] + .05)  # Come down over the last few millimetres of closing.
        self.phase('close').move([np.r_[plan['at'] + lead, near], np.r_[plan['grip'] + lead, plan['meets']], np.r_[plan['grip'] + lead, CLOSED]], 1.)
        self.stand(.3, .15)  # The jaws' force must build up before they carry anything.
        self.phase('lift').move([np.r_[plan['lift'], CLOSED]], 1.5)
        self.stand(.3, .1)
        if self.pose[2] - self.start[2] < .01:
            raise Failed('piece was not picked up')

    def grasp(self):
        self.pick()
        points = self.points()
        low, high = points[:, :2].min(0) - .015, points[:, :2].max(0) + .015
        below = self.scene.others(self.target)
        below = below[((below[:, :2] >= low) & (below[:, :2] <= high)).all(1), 2]
        rise = .035 - (points[:, 2].min() - max([TABLE_Z, *below]))
        if rise > 0:
            site = self.arm.site(self.world.joints())[:3]
            q = self.arm.ik(site + [0, 0, rise], self.plan['heading'], self.recorder.request, self.plan['pitch'])
            if q is not None:
                self.recorder.move([np.r_[q, CLOSED]], 1.2)
                self.recorder.hold(.3)
        before = self.in_hand()
        self.phase('hold').hold(1.4)
        return self.grasp_result(before)

    def grasp_result(self, before):
        """Whether both jaws held this very piece in the air through the ``hold`` phase, where it was in the hand at ``before``.

        A piece that fell or stayed behind lies as still as one in the hand, so stillness alone proves nothing. Where
        a ``lift`` was recorded, the piece must also have come along with the hand since that began.
        """
        recorder = self.recorder
        slip = float(np.linalg.norm(self.in_hand() - before) * 1e3)
        grip = min(recorder.gripped[link] for link in planner.FINGERS) / max(1, recorder.held_ticks)
        report = dict(slip_mm=slip, supported_ticks=int(recorder.supported), rise_mm=float(recorder.least_rise * 1e3), grip_share=float(grip))
        carried = True
        lift = next((row for row in recorder.observations if row[1] == 'lift'), None)
        if lift:
            _, _, _, arm, bodies = lift
            hand, piece = np.asarray(arm[4], float), np.asarray(bodies[self.target], float)
            report['drift_mm'] = float(np.linalg.norm(self.in_hand() - rotation(hand[3:]).T @ (piece[:3] - hand[:3])) * 1e3)
            carried = report['drift_mm'] <= CARRIED_MM
        return not recorder.supported and slip <= 2 and report['rise_mm'] >= 10 and grip >= HELD_SHARE and carried, report

    def place(self):
        self.pick()
        arm, recorder, goal = self.arm, self.recorder, np.asarray(self.plan['goal'])
        site = arm.site(self.world.joints())
        path = planner.carry_path(arm, site, self.plan['heading'], self.plan['pitch'], self.pose, self.cloud, goal, recorder.request)
        if path is None:
            raise Failed('goal is out of reach with the piece as held')
        across, down, heading = path
        held = self.in_hand()
        self.phase('transport').move(across, max(2., len(across) * .005 / .05), run_on=self.run_on(.3))
        self.stand(.3)
        if np.linalg.norm(self.in_hand() - held) > .01:
            raise Failed('piece was dropped')
        return self.set_down(lambda stop: recorder.move(down, 2., stop=stop), heading)

    def set_down(self, lower, heading, wait=None):
        """Bring the held piece down onto the table with ``lower(stop)``, let go of it after ``wait`` seconds, and go home. The hand is turned to ``heading``."""
        arm, recorder = self.arm, self.recorder
        on_table = lambda: self.points()[:, 2].min() - TABLE_Z < NEAR_TABLE and any({0, self.target + 1} == {int(a), int(b)} and gap <= 1e-5 for a, b, gap, *_ in self.world.current_contacts())
        self.phase('place')
        if lower(on_table):
            recorder.request = np.r_[np.asarray(self.world.joints())[:5], CLOSED]
        self.stand(.3, .05) if wait is None else recorder.hold(wait)
        # A hand that takes over from another one may have begun to open the jaws already. What is done takes no time again.
        self.phase('release')
        left = min(1., (arm.opened - recorder.request[5]) / (arm.opened - CLOSED - .05))
        if left > .02:
            recorder.move([np.r_[recorder.request[:5], arm.opened]], .8 * left)
            self.stand(.2)
        if recorder.touching and (left := min(1., (arm.fully_open - recorder.request[5]) / (arm.fully_open - arm.opened))) > .02:
            recorder.move([np.r_[recorder.request[:5], arm.fully_open]], .4 * left)
        away = -np.array([math.cos(heading), math.sin(heading)])  # Backs the fixed jaw off the piece.
        for rise in (0., 0., .008):
            if not recorder.touching:
                break
            q = arm.ik(arm.site(self.world.joints())[:3] + [*(away * .004), rise], heading, recorder.request, self.lean)
            if q is not None:
                recorder.move([np.r_[q, recorder.request[5]]], .6)
        opening, q = recorder.request[5], arm.up_from(self.world.joints(), heading, recorder.request, self.lean)
        if q is None:
            raise Failed('cannot lift away from the placed piece')
        self.phase('retract').move([np.r_[q, opening]], 1.2, run_on=self.run_on(.3))
        recorder.move([np.r_[arm.home[:5], opening]], 2.)
        first = self.pose
        self.phase('rest').hold(1.)
        return self.place_result(first)

    def place_result(self, first):
        """Whether the released piece lay still on the table at the goal through the ``rest`` phase, which began at pose ``first``.

        No other piece may have come along with it.
        """
        recorder, goal = self.recorder, np.asarray(self.plan['goal'])
        error = float(np.linalg.norm(self.resting_centre()[:2] - goal) * 1e3)
        height = float((self.points()[:, 2].min() - TABLE_Z) * 1e3)
        moved, support = float(np.linalg.norm(self.pose[:3] - first[:3]) * 1e3), float(sum(recorder.support))
        along = self.carried_along()
        good = error <= GOAL_MM and abs(height) <= 1 and moved <= .5 and not recorder.touching and support > 0 and along <= planner.CARRIED_ALONG * 1e3
        if self.area:
            error = self.area_error() * 1e3
            good = error <= self.area[2] * 1e3 and moved <= .5 and not recorder.touching and along <= planner.CARRIED_ALONG * 1e3
        return good, dict(goal_error_mm=error, height_mm=height, tilt_deg=self.tilt(), rest_motion_mm=moved, carried_along_mm=along)

    def push(self, reach=None, speed=0., first=None):
        """Slide the piece to the goal in one steered stroke. Only if that fails, start again: round it on the table, or else from above.

        A hand that is not at home brings itself to the first stroke with ``reach()`` and starts it at ``speed``;
        ``first`` is then where the piece's centre was before anything pushed it.
        """
        recorder, goal = self.recorder, np.asarray(self.plan['goal'])
        first = self.centre() if first is None else first
        stroke, shift, idle = self.plan, None, 0
        self.ends, self.lifts, self.strokes, self.first_idle, self.blocked = [], 0, 0, False, []

        def to_begin(seconds=1.5):
            if shift is None:
                self.phase('approach').move([stroke['above']], seconds, run_on=self.run_on(.3))
                self.phase('descend').move(stroke['path'][:1], 1.5, run_on=self.run_on(.05))  # Longer, and it would begin the stroke too high and slip over the piece.
                self.stand(.2)
            else:
                way = np.linalg.norm(np.diff([self.arm.site(q)[:2] for q in (recorder.request, *shift)], axis=0), axis=1).sum()
                self.phase('realign').move(shift, max(.8, way / SHIFT_SPEED), run_on=self.run_on(.1))
        for attempt in range(PUSH_STROKES):
            if reach and not attempt:
                planned = self.centre()
                reach()
                centre = self.centre()
                lower = self.arm.site(stroke['path'][0])[2] - planner.stroke_height(self.points()) > FALLEN  # It leaned on the hand or on another piece and fell when the hand came; the stroke would pass over it.
                if np.linalg.norm(goal - centre[:2]) > .008 and (lower or np.linalg.norm(centre[:2] - planned[:2]) > SLID_OFF):  # Or it was dragged along, and lies no longer before the jaws.
                    anew, way = self.again(goal)
                    if anew is not None:
                        stroke, shift = anew, way
                        if shift is None:
                            self.leave()
                        to_begin()
            else:
                to_begin(1.5 if attempt else 2.5)
            before = self.centre()
            if not attempt and np.linalg.norm(goal - before[:2]) <= .008:  # The way there brought it to its goal already.
                self.ends.append('at its goal')
                break
            self.ends.append(self.slide(stroke, 0. if attempt else speed))
            if not attempt:  # Before the hand is taken back, which may drag the piece along.
                self.first_idle = bool(np.linalg.norm(self.centre()[:2] - before[:2]) < .003)
            recorder.move([np.r_[np.asarray(self.world.joints())[:5], CLOSED]], .2, run_on=self.run_on(.1))  # Its target runs ahead of the hand; without this it would creep on.
            self.stand(.2)
            self.strokes = attempt + 1
            error, moved = np.linalg.norm(goal - self.centre()[:2]), np.linalg.norm(self.centre()[:2] - before[:2])
            idle = idle + 1 if moved < .001 else 0
            if error <= PUSH_DONE or idle and error <= .008 or idle > 1 or attempt + 1 == PUSH_STROKES:  # Within the success limit, millimetres are not worth another stroke.
                break
            stroke, shift = self.again(goal)
            if stroke is None:
                self.stuck = True
                break
            if shift is None:
                self.lifts += 1
                self.leave()
        self.leave()
        recorder.move([np.r_[self.arm.home[:5], CLOSED]], 2.)
        self.phase('rest').hold(1.)
        return self.push_result(first)

    def again(self, goal):
        """``(next stroke, way to its start along the table)``. The way is None if the hand must rise to get there."""
        arm, points, centre, request = self.arm, self.points(), self.centre(), self.recorder.request
        others = self.other_points()
        others = np.vstack(others) if others else np.empty((0, 3))
        plan = lambda **which: planner.next_stroke(arm, points, centre, goal, (request, arm.home), cKDTree(np.vstack([others, points])), **which)
        met = lambda stroke: any(abs(planner.turned_by(stroke['heading'], turn)) < OTHER_SIDE for turn in self.blocked)  # The hand would stand as it did when it met the arm itself.
        here, there = arm.site(request), math.atan2(*(goal - centre[:2])[::-1])
        now = 2 * math.atan2(here[6], here[3])
        for quarter in sorted((1, -1, 0, 2), key=lambda k: abs(planner.turned_by(there + k * math.pi / 2, now)) + (k in (0, 2)) * .5):  # Turn the hand as little as possible.
            stroke = plan(quarters=(quarter,))
            if stroke is not None and not met(stroke) and (shift := planner.around(arm, request, stroke, points, centre, others)) is not None:
                return stroke, shift
        above = arm.ik(here[:3] + [0, 0, .05], now, request)  # Where ``leave`` lifts the hand to, from which it goes straight to above the next stroke.
        begin = request if above is None else np.r_[above, CLOSED]
        for quarter in (1, 0, -1, 2):
            if (stroke := plan(quarters=(quarter,))) is not None and not met(stroke) and arm.passes_itself([begin, stroke['above'], stroke['path'][0]]):
                return stroke, None
        return None, None

    def leave(self):
        """Lift the hand straight off the table."""
        here = self.arm.site(self.recorder.request)
        heading = 2 * math.atan2(here[6], here[3])
        q = next((q for dz in (.05, .04, .03, .02) if (q := self.arm.ik(here[:3] + [0, 0, dz], heading, self.recorder.request)) is not None), None)
        if q is not None:
            self.phase('retract').move([np.r_[q, CLOSED]], 1.2, run_on=self.run_on(.3))

    def slide(self, stroke, speed=0.):
        """Push along ``stroke`` toward its aim, steering by where the piece really is. Returns why it ended. ``speed`` is the hand's at the start."""
        recorder, arm, aim = self.phase('push'), self.arm, stroke['aim']
        face = lambda pose: pose[:2] + (rotation(pose[3:]) @ planner.JAW_FACE)[:2]
        here, heading = arm.site(recorder.request), stroke['heading']
        jaws, z, start = face(here), arm.site(stroke['path'][0])[2], self.centre()[:2]
        way = facing = math.atan2(*(aim - start)[::-1])
        gone, met, trail, rise, high = 0., False, [], 0., max(0., here[2] - z)
        met_at, climbing, clear = None, 0, False
        while True:
            high = max(0., high - SINK_SPEED * STEER_DT)  # A hand that starts too high comes down at once, or it would pass over a flat piece.
            centre, there = self.centre()[:2], arm.site(self.world.joints())
            hand = face(there)
            # Under way the hand sinks by a millimetre or two. Once it scrapes along the table, pulling harder only jams it: let it rise first.
            scraping = any(body == 0 for _, body, *_ in self.world.current_arm_contacts())
            low = z - there[2]
            rise = min(rise + .0002, .004) if scraping else float(np.clip(rise + .05 * low, 0., .004)) if low > -.0015 else rise
            left, ahead = aim - centre, np.array([math.cos(way), math.sin(way)])
            met = met or bool(recorder.touching) or np.linalg.norm(centre - start) > .001  # The engine lists only overlapping bodies as contacts, and a pushed piece may keep a hair of clearance.
            if np.degrees(np.abs(recorder.request - np.asarray(self.world.joints()))[:5].max()) > .75 * BEHIND_DEG:
                return 'held up'
            if left @ ahead <= .001 or np.linalg.norm(left) <= .0015:
                return 'arrived'
            if met:
                if met_at is None:
                    met_at = hand, centre
                lead = float(((hand - met_at[0]) - (centre - met_at[1])) @ ahead)  # How much farther the hand has gone than the piece since they met.
                climbing = climbing + 1 if there[2] - (z + high + rise) > CLIMBED else 0
                if lead > SLID_PAST or climbing > .1 / STEER_DT:
                    return 'slid past'
                trail.append((gone, centre))
                back = next((at for way_then, at in reversed(trail) if gone - way_then >= STUCK_WAY), None)
                if back is not None and np.linalg.norm(centre - back) < .2 * STUCK_WAY:
                    return 'stuck'
                beside = float(np.array([-math.sin(facing), math.cos(facing)]) @ (centre - hand))  # Along the broad side of the jaws.
                if abs(beside) > SLID_OFF and np.linalg.norm(left) > planner.STEER_UNTIL:
                    return 'slid off'
                want = planner.steer(beside, centre, aim, way)
                way += float(np.clip(planner.turned_by(want, way), -TURN_RATE * STEER_DT, TURN_RATE * STEER_DT))
                if np.linalg.norm(left) > .03:  # Keep the broad side of the jaws square to the way ahead.
                    facing += float(np.clip(planner.turned_by(math.atan2(*left[::-1]), facing), -FACE_RATE * STEER_DT, FACE_RATE * STEER_DT))
            elif gone > .045:
                return 'missed'
            speed = min(SLIDE_SPEED, speed + SLIDE_RAMP * STEER_DT, .004 + math.sqrt(2 * SLIDE_RAMP * max(0., np.linalg.norm(left) - .002)))
            if np.linalg.norm(jaws - hand) < (SCRAPE_LEASH if scraping else LEASH):  # Beyond this the arm is held up; pulling harder would make it jump.
                jaws = jaws + speed * STEER_DT * np.array([math.cos(way), math.sin(way)])
            gone += speed * STEER_DT
            turn = heading + facing - math.atan2(*(aim - start)[::-1])
            site = jaws - (rotation([math.cos(turn / 2), 0., 0., math.sin(turn / 2)]) @ planner.JAW_FACE)[:2]
            q = arm.ik([*site, z + high + rise], turn, recorder.request)
            if q is None:
                return 'out of reach'
            # The way was free when it was planned, but the hand has steered and turned since. Pushed against the arm it would ride up and pass over the piece.
            folded = not arm.lessons and (arm.jams(np.r_[q, CLOSED]) or any({one, other} & {0, 1} and {one, other} & {4, 5} for one, other, *_ in self.world.current_self_contacts()))
            if folded and (clear or gone > GET_CLEAR):
                self.blocked.append(turn)
                return 'blocked by the arm itself'
            clear = clear or not folded
            first, last, count = recorder.request, np.r_[q, CLOSED], round(STEER_DT / DT)
            for i in range(1, count + 1):
                recorder.request = first + (last - first) * i / count
                recorder.tick()

    def push_result(self, first):
        """Whether the piece moved from centre ``first`` to the goal without being pinched."""
        recorder, goal = self.recorder, np.asarray(self.plan['goal'])
        error, moved = (float(np.linalg.norm(self.centre()[:2] - p) * 1e3) for p in (goal, first[:2]))
        good = error <= 8 and moved >= 10 and not recorder.pinched
        return good, dict(goal_error_mm=error, moved_mm=moved, tilt_deg=self.tilt(), pinched_ticks=int(recorder.pinched))


def saved_grasp_held(trajectory):
    """``(held, report)`` for a recorded grasp from its saved poses alone, without running physics.

    Contact forces are not saved, so this checks only that the piece stayed raised through the hold and came along
    with the hand from the start of the lift. ``grasp_result`` also requires both jaws on it and nothing under it.
    """
    phase, target = trajectory['phase'], trajectory.command['target_index']
    hands, pieces = trajectory['arm_poses_xyz_wxyz'][:, 4], trajectory['body_poses_xyz_wxyz'][:, target]
    rows = np.flatnonzero(phase == 'hold')
    if not (phase == 'lift').any() or not len(rows):
        return False, {}
    place = [rotation(hands[i][3:]).T @ (pieces[i][:3] - hands[i][:3]) for i in (np.flatnonzero(phase == 'lift')[0], *rows)]
    report = dict(drift_mm=float(np.linalg.norm(np.asarray(place[1:]) - place[0], axis=1).max() * 1e3), rise_mm=float((pieces[rows, 2] - pieces[0, 2]).min() * 1e3))
    return report['drift_mm'] <= CARRIED_MM and report['rise_mm'] >= 10, report


def replay(arm, trajectory, policy_rate=False):
    """Run a recording's requested joint targets again and measure the outcome as the recorder did.

    With ``policy_rate`` the targets are only read at camera frames, 30 a second, and joined by
    straight lines, as a policy would send them. Returns ``(success, report, largest joint error in radians)``.
    The process must use the recording's own engine build and settings.
    """
    engine(trajectory.doc['engine'], trajectory.folder.parents[2] / 'engine')
    command, target, ticks = trajectory.command['phrase'], trajectory.command['target_index'], trajectory.observation_ticks
    requested, phases = trajectory['requested_joint_targets_rad'], trajectory['tick_phase']
    if policy_rate:
        known = ticks[ticks < len(requested)]
        requested = np.stack([np.interp(np.arange(len(requested)), known, column) for column in requested[known].T], 1)
    scene = planner.Scene(trajectory.pile.part_bytes, np.asarray(trajectory['body_poses_xyz_wxyz'][0]), trajectory.static_boxes)
    plan = dict(goal=trajectory.command['goal_xy'])
    if command == 'view':
        wrist = planner.WristView(arm, scene)
        plan.update(wrist=wrist, fovy=float(wrist.model.cam_fovy[wrist.camera]))
    demo = Demonstration(arm, scene, command, target, plan, saved=True)
    recorder, before = demo.recorder, None
    # What each check compares the end with, taken as the recorder's motions take it.
    phase_and_state = dict(grasp=('hold', demo.in_hand), place=('rest', lambda: demo.pose), push=('approach', demo.centre)).get(command)
    for phase, request in zip(phases, requested, strict=True):
        if phase_and_state and before is None and phase == phase_and_state[0]:
            before = phase_and_state[1]()
        recorder.phase, recorder.request = str(phase), np.asarray(request, float)
        recorder.tick()
    success, report = demo.with_camera(*(demo.view_result() if command == 'view' else getattr(demo, f'{command}_result')(before)))
    return bool(success), report, float(np.abs(np.asarray(recorder.q) - trajectory['tick_joint_positions_rad']).max())


def record(arm, pile, scene, command, target, plan, placement, timing=None):
    """Run one plan. Returns ``(doc, channels, report)``; ``doc['success']`` is the measured outcome.

    A ``timing`` dict receives the physics cost; a few ticks of shifting pieces can take most of it.
    """
    legophys, demo = engine(dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS)), Demonstration(arm, scene, command, target, plan)
    try:
        success, report = demo.run()
    except Failed as error:
        success, report = False, dict(failure=str(error))
    channels = demo.recorder.channels()
    if timing is not None:
        cost = np.asarray(demo.recorder.step_seconds)
        slow = {phase: float(cost[(channels['tick_phase'] == phase) & (cost > 1)].sum()) for phase in dict.fromkeys(demo.recorder.tick_phase)}
        timing.update(ticks=len(cost), median_ms=float(np.median(cost) * 1e3), physics_s=float(cost.sum()),
                      ticks_over_1s=int((cost > 1).sum()), over_1s_by_phase_s={phase: s for phase, s in slow.items() if s})
    digest = hashlib.sha256()
    for name in sorted(channels):
        digest.update(name.encode() + np.ascontiguousarray(channels[name]).tobytes())
    checksum = digest.hexdigest()
    doc = dict(
        trajectory_id='traj_' + checksum[:20], recording_id=f'{pile.path.parent.name}-{command}-{target}-{checksum[:8]}', recording_sha256=checksum,
        source='scripts/collect_trajectories.py', pile_id=pile.path.parent.name, pile_sha256=pile.sha256, robot_sha256=arm.robot.sha256,
        seed=int(pile.path.parent.name.split('_')[1]), command=dict(phrase=command, target_index=target, goal_xy=plan.get('goal'), **(BOX_GOAL if command == 'place' else {})),
        target_boxes=None, static_boxes=scene.walls, control_dt_s=DT, success=bool(success), sft_exclusion=None, prefix_ticks=None, prefix_sha256=None,
        engine=dict(version=legophys.__version__, commit=ENGINES[ENGINE_SHA256]['commit'], native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS),
        placement=placement, outcome=report)
    return doc, channels, report
