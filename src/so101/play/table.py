"""The physics of the play page: one pile, one arm, and the commands a person gives.

An attempt is a ``PolicyTrial``, so it steps the engine and is judged exactly as in the tests. Only its start is new:
the arm stands where the person put it, with no recording that proves the command possible. A command may also continue
from the state that the one before it reached.
"""
import copy
import math
import time

import numpy as np
from scipy.spatial import cKDTree

from so101 import arm_planner as planner
from so101 import all_grasps, any_grasps, command_continuation, demo_recorder
from so101.demo_recorder import DT, FPS, Demonstration, Recorder
from so101.episodes import _own
from so101.grasp_continuation import quaternion
from so101.play.area import LARGEST, SMALLEST, freest_spot
from so101.play.base import HERE, seen_from
from so101.policy_trial import LIFTED, SETTLE_S, PolicyTrial, next_frame_tick

COMMANDS = ('grasp', 'place', 'push', 'view')
WITH_GOAL = ('place', 'push')
# Seconds. The tests allow one and a half times the length of a recording; these are that for a usual one.
LIMITS = dict(grasp=15., place=30., push=30., view=8.)
HISTORY = 4  # Observations the model is shown at each decision.
PLANNING_S, WAY_S = 1800., 600.  # Seconds after which the planner looks for no further way, and that the physics of one may take.
TWISTS, WIDEST = tuple(math.radians(degrees) for degrees in (0, 15, -15, 30, -30)), .026
LEANS = tuple(math.radians(degrees) for degrees in (0, -7.5, 7.5, -15, 15, -22.5, 22.5, -30, 30, -37.5, -45, -52.5, -60, 37.5, 45))
# What the planner allows itself where nothing gentler works, step by step: metres by which its fingers shove neighbours aside, jaws that close at a slant to the piece's sides, wider pieces, finer leans.
SHOVES = (dict(by=.006), dict(by=.008), dict(by=.008, twists=TWISTS), dict(by=.008, width=WIDEST), dict(by=.01), dict(by=.01, pitches=LEANS, twists=TWISTS, width=WIDEST))
ANYWHERE = ((None, 3), (dict(by=.004), 3), (dict(by=.01), 4))  # The same for hands from anywhere, each with the grasps to try.
NEAR, MORE = ((None, 2), (dict(by=.004), 3), (dict(by=.01), 4)), 8  # And for hands near one that stands at the piece; and the grasps of each kind from anywhere that are tried when all else has failed.
MOST_GRASPS = 6  # Failed grasps of the listed kinds after which the planner tries no more of those.
AFTER_S = 3.  # Seconds after the planner's motion in which its outcome may still prove itself.
TABLE = 5.  # Metres from the robot to where the engine's table ends.
FAR_BASE = .9  # Metres that the robot may be moved from its first place.
FAR_OUT, DROP, FALL_S = 1., .002, 3.  # For a piece put somewhere by hand: metres from the robot's first place at most, metres that it falls at least, and seconds that a pile may take to lie still.
FAR_REACH, OFF_CENTRE = .435, .02  # Metres from the arm's turning axis that the gripper gets to low over the table; and from a spot at which the hand may be when it takes a piece or puts it there.
DEEP = .0003  # Metres that the arm may overlap a piece at a start; the engine then parts them without a jolt.
NAMES = ('shoulder', 'upper arm', 'forearm', 'wrist', 'gripper', 'moving finger')


class Refused(ValueError):
    """What the person asked for is not possible; the text says why, in words for the page."""


class Stopped(Exception):
    """The person does not want to wait for the planner any longer."""


class _Changed:
    """The robot file with a part of its description replaced."""

    def __init__(self, robot, **changes):
        self._robot, self.doc = robot, dict(robot.doc, description=robot.doc['description'] | changes)

    def __getattr__(self, name):
        return getattr(self._robot, name)


def posed(arm, q):
    """``arm``, but worlds built with it start at joints ``q``."""
    other = copy.copy(arm)
    other.robot = _Changed(arm.robot, q=[float(value) for value in q])
    return other


def on_wide_table(arm):
    """``arm``, but its table goes on for ``TABLE`` metres. In recordings it ends 60 cm from the robot, which matters once the robot is moved. What it does is not for a policy to learn from."""
    other = copy.copy(arm)
    other.lessons = False
    other.robot = _Changed(arm.robot, fixed=[dict(thing, size=[TABLE, TABLE, *thing['size'][2:]]) if thing['kind'] == 'plane' else thing for thing in arm.robot.doc['description']['fixed']])
    return other


class FreeTrial(PolicyTrial):
    """An attempt from any state: a fresh scene, or what an earlier attempt left behind."""

    def __init__(self, arm, demo, command, target, goal, limit_s, jaw=None, carry=None):
        """``jaw``: where the gripper goes while the scene settles, None for not settling.

        ``carry`` is an earlier trial with this piece still in the hand; its resting place and its lift then count, as
        the recording's do in a late start.
        """
        self.own_build, self.command, self.goal = True, command, goal
        demo.command = demo.recorder.command = command
        demo.plan = dict(goal=goal)
        if command == 'view':
            scene = planner.Scene(demo.scene.parts, np.asarray(demo.world.poses(), float), demo.scene.walls)
            demo.plan.update(wrist=planner.WristViewAside(arm, scene), fovy=planner.camera_fovy(arm))
        self.start(demo, np.asarray(arm.world.arm_limits(), float))
        recorder = demo.recorder
        if jaw is not None:
            recorder.phase, recorder.request = 'settle', np.r_[recorder.request[:5], jaw]
            for _ in range(round(SETTLE_S / DT)):
                self._tick(recorder.request)
        while len(recorder.requested) != round(recorder.observations[-1][0] / DT):
            self._tick(recorder.request)
        if carry is not None:
            recorder.pinched = recorder.touched_piece = 0
            tick = len(recorder.requested)
            self.late = dict(phase='move', offset_s=0., occurrence=0, joint_offset=[0.] * 6, tick=tick, time_s=tick * DT, remaining_s=limit_s,
                             first=carry.first, most_lift=carry.most_lift)
        self.first_tick = len(recorder.requested)
        self.begin(limit_s)


def under_foot(points):
    """Whether any of ``points`` lies where the robot's foot is. The engine knows no contact with the foot."""
    x, y = points[:, 0], points[:, 1]
    return bool(((np.hypot(x, y) < .085) | ((x < 0) & (x > -.12) & (np.abs(y) < .07))).any())  # As arm_planner.base_is_clear.


def fresh(arm, parts, poses, walls, q, saved):
    """A world with nothing moving: the pieces at ``poses`` and the arm at ``q``."""
    scene = planner.Scene(parts, np.asarray(poses, float), walls)
    return Demonstration(posed(arm, q), scene, 'grasp', 0, {}, saved=saved)


def retarget(demo, command, target):
    """The same running world under a new command: what is measured begins anew here."""
    other = object.__new__(Demonstration)
    other.arm, other.scene, other.plan, other.target, other.command, other.world = demo.arm, demo.scene, {}, target, command, demo.world
    other.recorder = Recorder(demo.world, target, command)
    other.recorder.request = np.array(demo.recorder.request, float)
    other.start = np.asarray(demo.world.poses(), float)[target]
    other.cloud = planner.surface_points(demo.scene.parts[target])
    return other


class Snapshot:
    """An attempt at its first moment, from which it can be made again and again."""

    def __init__(self, trial):
        self.state, self.trial, self.world = trial.demo.world.save(), self._copy(trial), trial.demo.world

    @staticmethod
    def _copy(trial):
        trial = copy.copy(trial)
        trial.demo = copy.copy(trial.demo)
        trial.demo.recorder = copy.copy(trial.demo.recorder)
        for thing in (trial, trial.demo.recorder):
            for name, value in vars(thing).items():
                setattr(thing, name, _own(value))
        return trial

    def begin(self):
        self.world.reset(self.state)
        self.world.configure_impulse_ledger()
        trial = self._copy(self.trial)
        trial.demo.recorder.spent = 0.
        return trial


def chain(arm):
    """How the arm hangs together, for whoever moves it without the engine: page/arm.js does.

    For each joint where its link lies in the one before, and the axis and a point of it in the link's own frame. Taken
    from the engine's own forward kinematics, at zero and with each joint turned by one radian.
    """
    split = lambda pose: (np.asarray(pose[:3], float), planner.rotation(pose[3:]))
    links = lambda q: [split(pose) for pose in np.asarray(arm.world.arm_fk([float(value) for value in q]), float)]
    limits, rest, before, joints = np.asarray(arm.world.arm_limits(), float), links(np.zeros(6)), (np.zeros(3), np.eye(3)), []
    for i, (place, turn) in enumerate(rest):
        moved_place, moved = links(np.eye(6)[i])[i]
        swing, shift = turn.T @ moved, turn.T @ (moved_place - place)  # In the link's own frame.
        axis = np.array([swing[2, 1] - swing[1, 2], swing[0, 2] - swing[2, 0], swing[1, 0] - swing[0, 1]]) / (2 * np.sin(1.))
        pivot = np.linalg.lstsq(np.eye(3) - swing, shift, rcond=None)[0]
        joints.append(dict(at=(before[1].T @ (place - before[0])).tolist(), turn=quaternion(before[1].T @ turn).tolist(), axis=axis.tolist(), pivot=pivot.tolist(), limits=limits[i].tolist()))
        before = place, turn
    site, (place, turn) = arm.site(np.zeros(6)), rest[4]
    return dict(joints=joints, hand=dict(at=(turn.T @ (site[:3] - place)).tolist(), fingers=(-turn.T @ planner.rotation(site[3:])[:, 2]).tolist()))


class Table:
    """What the page works with. Every method answers with plain data; ``Refused`` carries a text for the person."""

    def __init__(self, arm):
        self.arm, self.home, self.limits = arm, np.asarray(arm.home, float), np.asarray(arm.world.arm_limits(), float)
        self.demo = self.trial = self.snapshot = self.ways = None
        self.running = False

    # --- setting up -------------------------------------------------------------------------------------------------

    def load(self, scene, exact=False):
        """``scene``: parts (raw catalog bytes), poses and walls, as a recording begins.

        For about one recording in thirty the engine turns a piece by the last bit when it is put down. ``exact`` undoes
        that, for comparing with the recording; in a big pile the search takes half a minute, and nobody can see it.
        """
        self.parts, self.walls = tuple(scene['parts']), scene['walls']
        self.base = HERE
        self.first = np.asarray(scene['poses'], float)
        self.q, self.jaw_set = self.home, False
        self._fresh(self.first, saved=exact)
        return self.state()

    def _fresh(self, poses, saved=False):
        self.demo = fresh(self.arm, self.parts, poses, self.walls, self.q, saved)
        self.trial = self.snapshot = None
        self.running = False

    def restore_pile(self):
        """All pieces back to where they lay when the pile was chosen, the robot too, and the arm to where the person last put it."""
        self._need_pile()
        self.base = HERE
        if self.problem(self.q, self.first):
            self.q, self.jaw_set = self.home, False
        self._fresh(self.first)
        return self.state()

    def _need_pile(self):
        if self.demo is None:
            raise Refused('Choose a pile first.')
        if self.running:
            raise Refused('The robot is still moving. Stop it first.')

    def _joints(self, q):
        q = np.asarray(q, float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise Refused('A position needs six joint angles.')
        return np.clip(q, self.limits[:, 0], self.limits[:, 1])

    def problem(self, q, poses=None):
        """Why the arm cannot stand at ``q``: ``dict(text, pieces)``, or None. The engine itself says what overlaps."""
        poses = np.asarray(self.demo.world.poses(), float) if poses is None else poses
        world = fresh(self.arm, self.parts, poses, self.walls, q, saved=False).world
        pieces, table = {}, set()
        for link, body, gap, *_ in world.current_arm_contacts():
            if gap < -DEEP:
                if body > 0:
                    pieces.setdefault(int(body) - 1, set()).add(int(link))
                else:
                    table.add(int(link))
        if table:
            return dict(text=f"The {' and '.join(NAMES[link] for link in sorted(table))} would be inside the table or a wall.", pieces=sorted(pieces))
        if pieces:
            links = sorted(set().union(*pieces.values()))
            return dict(text=f"The {' and '.join(NAMES[link] for link in links)} would be inside {'a piece' if len(pieces) == 1 else f'{len(pieces)} pieces'}.", pieces=sorted(pieces))
        if any(gap < -DEEP for _, _, gap, *_ in world.current_self_contacts()):
            return dict(text='The arm would be inside itself.', pieces=[])
        return None

    def check(self, q):
        """Where the arm would be at ``q`` and whether it can stand there. Changes nothing."""
        self._need_pile()
        q = self._joints(q)
        return dict(joints=q.tolist(), arm=np.asarray(self.arm.world.arm_fk(q.tolist()), float).tolist(), hand=self.arm.site(q).tolist(), problem=self.problem(q))

    def reach(self, q, position):
        """``check`` at the joints that bring the point between the fingers to ``position``, with the hand turned as it is at ``q``."""
        self._need_pile()
        q, position = self._joints(q), np.asarray(position, float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise Refused('That is not a point.')
        turn, solve = planner.rotation(self.arm.site(q)[3:]), self.arm.robot.ik
        found = solve(self.arm.world, 'grasp', position.tolist(), 0., seed=q.tolist(), desired_rot=turn.tolist(), rotation_tolerance=.05)
        if not found[3]:  # Not with exactly this tilt, so with the hand pointing straight down.
            found = solve(self.arm.world, 'grasp', position.tolist(), float(np.arctan2(position[1], position[0])), seed=q.tolist())
        if not found[3]:
            return self.check(q) | dict(reached=False)
        return self.check(np.r_[np.asarray(found[0], float)[:5], q[5]]) | dict(reached=True)

    def holding(self):
        """The piece that both fingers press on, or None."""
        if self.trial is None:
            return None
        links = {}
        for link, body, *_ in self.demo.world.current_arm_contacts():
            if body > 0 and link in planner.FINGERS:
                links.setdefault(int(body) - 1, set()).add(int(link))
        held = [body for body, touching in links.items() if len(touching) == 2]
        return self.demo.target if self.demo.target in held else held[0] if held else None

    def move(self, q, jaw_set=False):
        """Put the arm at ``q`` without passing through anything in between. ``jaw_set``: the person chose the gripper too."""
        self._need_pile()
        if self.holding() is not None:
            raise Refused('The hand holds a piece. Give it a command, or reset, before moving the arm by hand.')
        q = self._joints(q)
        if problem := self.problem(q):
            raise Refused(problem['text'])
        self.q, self.jaw_set = q, bool(jaw_set)
        self._fresh(np.asarray(self.demo.world.poses(), float))
        return self.state()

    def rest(self):
        """The arm's rest position, where recordings and tests begin."""
        return self.move(self.home)

    def put(self, piece, pose):
        """Let go of ``piece`` a little above whatever lies under ``pose``, whose height does not count. ``fall`` does the rest."""
        self._need_pile()
        pose = np.asarray(pose, float)
        if not isinstance(piece, int) or not 0 <= piece < len(self.parts) or pose.shape != (7,) or not np.isfinite(pose).all() or not .5 < np.linalg.norm(pose[3:]) < 2:
            raise Refused('That is not a place for a piece.')
        if self.holding() is not None:
            raise Refused('The hand holds a piece. Give it a command, or go back to the start, before moving pieces by hand.')
        poses = np.asarray(self.demo.world.poses(), float)
        pose[3:] /= np.linalg.norm(pose[3:])
        cloud = lambda i, at: planner.dense_points(self.parts[i]) @ planner.rotation(at[3:]).T + at[:3]
        own = cloud(piece, pose)
        middle = seen_from(self.base, [[*planner.box_centre(own), 1., 0., 0., 0.]], back=True)[0]
        if np.linalg.norm(middle[:2]) > FAR_OUT:
            raise Refused('That is not on the table.')
        others = np.vstack([planner.box_points(*wall) for wall in self.walls] + [cloud(i, at) for i, at in enumerate(poses) if i != piece] + [np.zeros((0, 3))])
        rise = planner.TABLE_Z - own[:, 2].min()
        if len(others):
            near = cKDTree(others[:, :2]).query_ball_point(own[:, :2], .003)
            rise = max(rise, max((others[found, 2].max() - z for found, z in zip(near, own[:, 2]) if found), default=-np.inf))
        pose[2] += rise + DROP
        poses[piece] = pose
        if under_foot(own) or self.problem(self.q, poses):
            raise Refused('The robot is in the way there.')
        self._fresh(poses)
        world, request = self.demo.world, np.asarray(self.q, float)
        gravity, stiffness = world.arm_gravity_torque(request.tolist())
        world.control([*(request[:5] + np.asarray(gravity[:5]) / stiffness), request[5]])
        self.running, self.fallen, self.calm = True, 0, 0
        return self.state()

    def fall(self, stopped=False):
        """The next fiftieth of a second after ``put``. ``running`` is over once everything lies still, or when ``stopped``."""
        world = self.demo.world
        if not stopped:
            world.step(round(.02 / DT))
            self.fallen += 1
            self.calm = self.calm + 1 if all(speed < .002 and spin < .1 for speed, spin in world.speeds()) else 0
        if stopped or self.calm >= 10 or self.fallen >= FALL_S * 50:
            self._fresh(np.asarray(world.poses(), float))  # As after ``move``: nothing moves, and the arm is exactly where it was put.
        return self.state() | dict(time=self.fallen * .02)

    def stand(self, base):
        """Move the robot over the table: ``base`` is its place and direction (x, y, angle), as seen from where it stood when the pile was chosen.

        Everything here is told from the robot, so it is the pieces that get other numbers. The joints stay.
        """
        self._need_pile()
        base = np.asarray(base, float)
        if base.shape != (3,) or not np.isfinite(base).all():
            raise Refused('That is not a place for the robot.')
        if self.holding() is not None:
            raise Refused('The hand holds a piece. Give it a command, or go back to the start, before moving the robot.')
        if np.linalg.norm(base[:2]) > FAR_BASE:
            raise Refused('That is too near the edge of the table.')
        poses = seen_from(base, seen_from(self.base, np.asarray(self.demo.world.poses(), float), back=True))
        if any(under_foot(points) for points in planner.Scene(self.parts, poses, []).clouds):
            raise Refused('The robot cannot stand there: pieces are in the way.')
        if problem := self.problem(self.q, poses):
            raise Refused(problem['text'])
        self.base = base
        self._fresh(poses)
        return self.state()

    # --- commands ---------------------------------------------------------------------------------------------------

    def goal_notes(self, command, target, goal, area=None):
        """What speaks against this target spot, as texts for the person to see before the attempt. ``area``: the radius of a larger one, in which pieces may lie on each other."""
        self._need_pile()
        if goal is None or not 0 <= target < len(self.parts):
            return []
        if area and command == 'place':
            return [] if self._aim(target, goal, area) else ['The arm cannot get to any spot in this area. Move the area, or move or turn the robot.']
        notes, goal = [], np.asarray(goal, float)
        clouds = [planner.surface_points(raw) @ planner.rotation(pose[3:]).T + pose[:3] for raw, pose in zip(self.parts, np.asarray(self.demo.world.poses(), float))]
        middle = planner.box_centre(clouds[target])[:2]
        spot = clouds[target][:, :2] - middle + goal
        low, high = spot.min(0) - .001, spot.max(0) + .001
        if any(((cloud[:, :2] > low) & (cloud[:, :2] < high)).all(1).any() for i, cloud in enumerate(clouds) if i != target):
            notes.append('Other pieces lie at this spot. The piece must end up flat on the table, so this will probably fail.')
        if not .12 <= np.linalg.norm(goal) <= .32:
            notes.append('This spot is hard for the arm to reach.')
        if command == 'push' and np.linalg.norm(middle - goal) < .01:
            notes.append('A push has to move the piece by at least 1 cm.')
        return notes

    def _aim(self, target, goal, radius):
        """The spot in a larger target area at which this piece has most room now."""
        clouds = planner.Scene(self.parts, np.asarray(self.demo.world.poses(), float), []).clouds
        return freest_spot(clouds[target], np.vstack([np.zeros((0, 3)), *(cloud for i, cloud in enumerate(clouds) if i != target)]), (*goal, radius), self.within_reach)

    def begin(self, command, target, goal=None, limit_s=None, area=None):
        """Get ready for a command from the present state. Returns the settled state, from which the model takes over.

        ``area``: the radius of a circle round ``goal`` in which a placed piece may come to rest anywhere.
        """
        self._need_pile()
        if command not in COMMANDS:
            raise Refused('The robot knows grasp, place, push and view.')
        if not isinstance(target, int) or not 0 <= target < len(self.parts):
            raise Refused('Click the piece first.')
        if command in WITH_GOAL:
            goal = None if goal is None else np.asarray(goal, float)
            if goal is None or goal.shape != (2,) or not np.isfinite(goal).all():
                raise Refused('Click the target spot first.')
            goal = goal.tolist()
            if area and command == 'place':
                area = [*goal, float(np.clip(area, SMALLEST, LARGEST))]
                goal = self._aim(target, goal, area[2])
            if command == 'place' and not (goal and self.within_reach(goal)):
                raise Refused('The arm cannot get to that target spot. Choose another one, or move or turn the robot.')
        else:
            goal = None
        if command in ('grasp', 'place') and self.holding() != target and not self.within_reach(planner.box_centre(planner.dense_points(self.parts[target]) @ planner.rotation(self.demo.world.poses()[target][3:]).T + self.demo.world.poses()[target][:3])):
            raise Refused('The arm cannot get to that piece. Move or turn the robot.')
        limit_s = LIMITS[command] if limit_s is None else float(np.clip(limit_s, 2., 60.))
        held, carry, jaw = self.holding(), None, None
        if command == 'place' and held == target == self.demo.target:
            demo, carry = self.demo, self.trial
        else:
            demo = retarget(self.demo, command, target)
            if held is None and self.trial is None and self.jaw_set:
                jaw = self.q[5]
            elif held is None:  # As in recordings: the gripper opens or closes while the scene settles.
                jaw = self.arm.opened if command in ('grasp', 'place') else planner.CLOSED
        demo.area = area if command == 'place' and area else None
        self.snapshot = Snapshot(FreeTrial(self.arm, demo, command, target, goal, limit_s, jaw, carry))
        return self._run()

    def within_reach(self, goal):
        """Whether the arm turns and stretches far enough for a spot on the table. ``OFF_CENTRE`` more is allowed, as pieces are not always held in their middle."""
        x, y = np.subtract(goal[:2], np.asarray(self.arm.world.arm_fk([0.] * 6), float)[0, :2])  # From the axis about which the arm turns, 4 cm before the middle of its foot.
        far, over = math.hypot(x, y), abs(math.atan2(y, x)) - self.limits[0, 1]
        return far <= FAR_REACH + OFF_CENTRE and far * math.sin(min(max(over, 0.), math.pi / 2)) <= OFF_CENTRE

    def again(self):
        """The last command once more, from exactly the same start."""
        self._need_pile()
        if self.snapshot is None:
            raise Refused('There is no attempt to repeat yet.')
        return self._run()

    def _run(self):
        self._take(self.snapshot.begin())
        self.running = True
        return self.state()

    def reset(self):
        """Back to the start of the last command, without running it. Before any command this puts the pile back."""
        self._need_pile()
        if self.snapshot is None:
            return self.restore_pile()
        self._take(self.snapshot.begin())
        return self.state()

    def _take(self, trial):
        self.trial, self.demo, self.asked = trial, trial.demo, 0

    # --- the planner ------------------------------------------------------------------------------------------------

    def plan(self, stopped=lambda: False):
        """Try the planner's next way to carry out the command that ``begin`` or ``again`` got ready.

        Every way is carried out in the engine from exactly this start. Returns ``dict(tried, done, found)``; once it is
        ``done`` and one was ``found``, the scene is back at the start and ``follow`` plays that way. ``stopped`` is
        asked at every control tick.
        """
        if self.ways is None:
            self.ways, self.tried, self.orders, self.why, self.until = self._goings(stopped), 0, None, None, time.monotonic() + PLANNING_S
        patience, demo_recorder.ATTEMPT_LIMIT = demo_recorder.ATTEMPT_LIMIT, WAY_S
        try:
            report, going = next(self.ways, (None, None))
        except demo_recorder.Failed as error:  # Even letting go of what the hand is caught on can fail.
            report, going = None, None
            self.why = str(error)
        except Stopped:
            self.ways = None
            self._take(self.snapshot.begin())
            return dict(tried=self.tried, done=True, found=False, why=None)
        finally:
            demo_recorder.ATTEMPT_LIMIT = patience
        if report is not None:
            self.tried += 1
            if report['success']:  # Of several that work the one to take comes last.
                self.orders = np.array(going.recorder.requested[going.from_tick:], float)
            else:
                self.why = report['why']
        done = report is None or time.monotonic() > self.until
        if done:
            self.ways = None
            self._take(self.snapshot.begin())
            if self.orders is not None:
                self.trial.last_tick = max(self.trial.last_tick, self.trial.first_tick + len(self.orders) + round(AFTER_S / DT))
        return dict(tried=self.tried, done=done, found=self.orders is not None, why=self.why)

    def _goings(self, stopped):
        command, target, goal = self.trial.command, self.trial.demo.target, self.trial.goal
        pressed = self.holding() == target
        lifted = pressed and float(self.demo.pose[2] - self.demo.start[2]) > LIFTED

        def begin():
            trial = command_continuation.start_command(self.snapshot.begin(), command, target, goal, True)
            tick = trial.demo.recorder.tick

            def watched():
                if stopped():
                    raise Stopped
                tick()
            arm, trial.freed = trial.demo.arm, freed
            trial.demo.recorder.tick, arm.shover, arm.other_grasps, arm.avoid, arm.slanted = watched, shover, others, tuple(avoid), True
            return trial

        def ways():
            """First those that hardly touch another piece: a hand that stands at the piece already takes hold right there, then the usual grasps, finer ones, where the piece is exposed first, and hands from anywhere. If none works, hands that shove their neighbours aside: whether that goes well, carrying it out decides. As long as there are hands that differ from those that failed, more of them follow."""
            nonlocal shover, avoid, others
            worked, failed, lost, steps = False, [], [], [(None, None, 2)]
            if command in ('grasp', 'place') and not pressed:
                near, anywhere = ([(limits, which, tries) for limits, tries in some] for which, some in ((any_grasps.near_hand, NEAR), (any_grasps.any_hand, ANYWHERE)))
                gentle = sum(limits is None or limits['by'] < SHOVES[0]['by'] for limits, *_ in anywhere)  # Those that shove more than the listed ones come after them: they rarely pay.
                steps = [near[0], *steps, (None, all_grasps.exposed_first, 2), anywhere[0], *near[1:], *anywhere[1:gentle], *((limits, None, 2) for limits in SHOVES), *anywhere[gentle:], *((limits, which, MORE) for limits, which, _ in anywhere)]
                hand, piece = self.arm.site(np.asarray(self.demo.world.joints(), float)), self.demo.points() if self.demo.target == target else None
                if piece is None or np.linalg.norm(piece - hand[:3], axis=1).min() > any_grasps.AT_PIECE:
                    steps = [step for step in steps if step[1] is not any_grasps.near_hand]
            for limits, others, tries in steps:
                if not others and len(failed) >= MOST_GRASPS:
                    continue
                shover = limits and self.arm.shoving(**limits)
                avoid = failed + lost if others else list(failed)
                before = len(avoid)
                for report, going in command_continuation.goings(command, begin, pressed=pressed, lifted=lifted, tries=tries):
                    worked |= report['success']
                    if 'grasp' in report and not report['success']:
                        avoid.append(np.array(report['grasp']))
                    yield report, going
                if others:  # What the finer ones failed at must not take a try from the hands that shove.
                    lost += avoid[before:]
                else:
                    failed = avoid
                if worked:
                    return
        shover, avoid, others, freed = None, [], None, {}
        return ways()

    def follow(self):
        """One frame of the way that ``plan`` found, judged like a model's. After its end the hand stays where it is."""
        if not self.running:
            raise Refused('Nothing is running.')
        recorder = self.trial.demo.recorder
        first, end = len(recorder.requested) - self.trial.first_tick, next_frame_tick(len(recorder.observations)) - self.trial.first_tick
        if self.trial.frame(self.orders[min(tick, len(self.orders) - 1)] for tick in range(first, end)):
            return self.state()
        self.running = False
        return self.state() | dict(ended=self.verdict())

    def observation(self):
        """What a model needs for its next decision, named as the episode server names it."""
        trial = self.trial
        arrays = {key: value if key in ('time_s', 'joints', 'previous_applied') else value[-1:] for key, value in trial.newest(HISTORY).items()}
        since = trial.observe()
        arrays.update(since_joints=since['joints'], since_applied=since['previous_applied'], since_arm=since['arm_poses'], since_piece=since['body_poses'][:, trial.demo.target])
        info = dict(first=self.asked == 0, frame=len(trial.demo.recorder.observations) - 1, command=trial.command, target=trial.demo.target, goal=trial.goal, now=trial.now())
        self.asked += 1
        return info, arrays

    def still(self, q=None):
        """The present state as an observation, for a picture without any motion. With ``q`` the arm is thought to be there."""
        self._need_pile()
        world, target = self.demo.world, self.demo.target
        q = np.asarray(world.joints(), float) if q is None else self._joints(q)
        arm, bodies, rows = np.asarray(self.arm.world.arm_fk(q.tolist()), float), np.asarray(world.poses(), float), np.tile(q, (HISTORY, 1))
        return dict(first=True, frame=0), dict(time_s=np.arange(HISTORY) / FPS, joints=rows, previous_applied=rows, arm_poses=arm[None], body_poses=bodies[None],
                                               since_joints=q[None], since_applied=q[None], since_arm=arm[None], since_piece=bodies[None, target])

    def step(self, targets):
        """Run one frame, that is two rows of targets. The state it returns holds the verdict as ``ended`` once there is one."""
        if not self.running:
            raise Refused('Nothing is running.')
        if self.trial.run(targets):
            return self.state()
        self.running = False
        return self.state() | dict(ended=self.verdict())

    def stop(self):
        """End the attempt here; the scene stays as it is."""
        if not self.running:
            return self.state()
        self.running = False
        self.trial.failure, self.trial.success = 'stopped', False
        return self.state() | dict(ended=self.verdict())

    def verdict(self):
        outcome, area = self.trial.outcome(), self.trial.demo.area
        if area:
            outcome['area_error_mm'] = self.trial.demo.area_error() * 1e3
        return dict(outcome, command=self.trial.command, target=self.trial.demo.target, goal=self.trial.goal, area=area, reason=explain(self.trial.command, outcome, area))

    def state(self):
        world, trial = self.demo.world, self.trial
        shown = dict(joints=np.asarray(world.joints(), float).tolist(), arm=np.asarray(world.arm_poses(), float).tolist(), hand=self.arm.site(world.joints()).tolist(),
                     bodies=np.asarray(world.poses(), float).tolist(), running=self.running, base=[float(value) for value in self.base], time=0., held=self.holding(), can_repeat=self.snapshot is not None)
        if trial is not None:
            shown.update(time=(len(trial.demo.recorder.requested) - trial.first_tick) * DT, limit=(trial.last_tick - trial.first_tick) * DT,
                         command=trial.command, target=trial.demo.target, goal=trial.goal, area=trial.demo.area, now=trial.now())
        return shown

    def motion(self):
        """The whole attempt so far, to be kept in a file."""
        return self.trial.demo.recorder.channels()


def explain(command, outcome, area=None):
    """The verdict in plain words. It only retells what the checks measured."""
    measured, progress = outcome['measured'], outcome['progress']
    lifted, off = progress['most_lift_mm'], progress.get('final_goal_error_mm')
    if area and outcome['success']:
        return f"The piece lies still inside the area, {outcome['area_error_mm'] / 10:.1f} cm from its middle."
    if area and lifted >= 10 and off is not None:
        begin, inside = 'You stopped it. ' if outcome['failure'] == 'stopped' else 'Time ran out. ', outcome['area_error_mm'] <= area[2] * 1e3
        if inside and measured.get('carried_along_mm', 0.) > planner.CARRIED_ALONG * 1e3:
            return begin + f"The piece is in the area, but the hand carried another piece {measured['carried_along_mm'] / 10:.0f} cm along with it."
        return begin + ('The piece is in the area, but did not lie still there with the fingers off it for a second.' if inside
                        else f"It ended {outcome['area_error_mm'] / 10 - area[2] * 100:.1f} cm outside the area.")
    if outcome['success']:
        if command == 'grasp':
            return f"Both fingers held the piece at least {measured['rise_mm'] / 10:.1f} cm up for 1.4 seconds."
        if command == 'place':
            return f"The piece lies still on the table, {measured['goal_error_mm']:.0f} mm from the target. Up to 10 mm count."
        if command == 'push':
            return f'The piece slid to {off:.0f} mm from the target and stayed there. Up to 8 mm count.'
        return 'The camera kept the piece in the middle of its picture for 1 second.'
    why = outcome['failure']
    if why == 'touched a piece':
        return 'The arm touched a piece. A view must touch nothing.'
    if why and why.startswith('pinched'):
        return 'The fingers pinched the piece instead of pushing it.'
    begin = 'You stopped it. ' if why == 'stopped' else 'Time ran out. '
    if command == 'view':
        best = progress.get('best_off_centre')
        if best is None or best >= 1:
            return begin + 'The camera never had the piece in its picture.'
        return begin + ('The piece was in the middle of the picture, but not for a full second.' if best <= .15 else 'The piece never came to the middle of the camera picture.')
    if outcome['furthest'] == 'never touched the piece' and lifted < 10:
        return begin + 'The fingers never touched the piece.'
    if command == 'grasp':
        if lifted >= 10:
            return begin + f'The piece came up {lifted / 10:.1f} cm, but both fingers did not hold it still for 1.4 seconds.'
        return begin + ('The fingers touched the piece but did not lift it.' if lifted < 1 else f'The piece came up only {lifted:.0f} mm; 10 mm are needed.')
    if off is None:  # Stopped before the distance to the target was measured once.
        return begin + 'It ended before anything could be measured.'
    ended = f'It ended {off / 10:.1f} cm from the target.'
    if command == 'place' and lifted < 10:
        return begin + 'The piece was never properly lifted. ' + ended
    if off <= dict(place=10, push=8)[command]:
        if outcome['measured'].get('carried_along_mm', 0.) > planner.CARRIED_ALONG * 1e3:
            return begin + f"The piece is at the target, but the hand carried another piece {outcome['measured']['carried_along_mm'] / 10:.0f} cm along with it."
        return begin + 'The piece is at the target, but did not lie still there with the fingers off it for a second.'
    return begin + ended
