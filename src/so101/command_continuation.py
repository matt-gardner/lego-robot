"""Finish a view, place or push from wherever the arm is right now, by the smallest smooth motion that works.

``arm_planner`` plans each command from the arm's home. Here the arm stands or moves anywhere, perhaps touching or holding
something. ``goings(command, ...)`` tries ways to go on, shortest first, each from exactly the same state, and ends with the
one to take. As in ``grasp_continuation``, which does the grasps, a way counts only if the engine carries it out and the
recorder's own check passes; what happened before this moment is not the planner's doing and is not held against it.

``view``   one motion to the nearest joints from which the camera has the piece in the middle of its picture.
``place``  held already: ``carry`` it on, rising only as far as the way needs. Lying at the goal: ``let go``. Else grasp it first.
``push``   the hand well above or away from the piece: ``as recorded``. Behind the piece already: ``go on``. Else ``straight`` or ``along the table`` round it to a stroke, or ``from above`` where that is blocked.
"""
import math

import numpy as np
from scipy.spatial import cKDTree

from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101 import shake_off
from so101.arm_planner import CLOSED, TABLE_Z, rotation, turned_by
from so101.demo_recorder import DT
from so101.grasp_continuation import LEAST_S, LET_UP_QUICK_S, LEVER, arm_touches, follow, leg_seconds, move_hand, quick_way, smooth_way, turn_between

VIEW_HOLD = 2.2  # Seconds. Training windows are 1.8 s long, and staying is part of what a view teaches.
VIEW_AT = (.075, .145)  # Metres from camera to piece, inside what recordings use.
VIEW_ROOM = 1.3  # Times the pixels that the check asks for.
VIEW_EFFORT = np.array([1., 1., 1., .7, .5])  # Of turning each joint: the wrist moves the hand less than the shoulder does.
RISES = (0., .01, .02, .035, .05, .07)  # Metres above the higher end of a way.
FREE_AFTER = .25  # Share of a way after which nothing may be touched any more that was touched at its start.
SOFT_START, SOFT_END = .03, .055  # Metres from the ends of a way to a stroke within which fingers may brush loose pieces.
CRUISE, SMALL_RISE = .006, .003  # Least height of a carried piece above the table, and metres that it rises while it goes across, not before.
PIECE_ROOM = .0015  # Between a carried piece and others. Surface points lie 2 mm apart.
TURNS_MORE, TURN_ROOM, TURN_MORE_RATE = tuple(math.radians(d) for d in (3, 6, 9, 13, 18, 25)), math.radians(3), 1.  # If the hand would jam against the arm: turned by the least of these more, by a little beyond that if it can be, at so many radians a second.
JAMMED = 'hand would jam against the arm'
GOALS_APART = .06  # Metres between goals asked for from one state.
OUTSIDE = .13  # Share of place goals beyond the pile's walls: 178 of 1396 recordings.
AT_GOAL = .008  # Metres. A piece this near is let go where it is; the check allows 10 mm.
MISSED, AIMED = .06, ('as recorded', 'straight')  # Metres from the goal at which a piece may come to rest for the same way to be tried once more with another aim; and the kinds of way for which that is done.
RELEASE_UP = .003  # Metres. Recordings open the jaws with the piece this little above the table: 2.1 mm at the median, 3.0 mm for 95% of 171.
RELEASE_STILL = .005  # The same for a hand that has come to rest there: friction keeps it some millimetres above where it is told to be, and to be told again changes nothing.
SET_DOWN_S, SET_DOWN_SLOW_S, RESTS = .05, .3, .004  # Seconds to wait on the table before the jaws open, in lessons and elsewhere, and radians a joint may move in a hand at rest.
OVER_GOAL = .005  # Metres. A piece held this near to over its goal is let down at once and put right on the way.
SLANT_OFF, SLANT_LEAST, SLANT_PER, SINKS = .0165, .006, .4, .008  # Metres that a piece may be off its goal to be steered there on the way down, the height needed for that (so much, and so much more for each metre off), and metres a second that the hand must be sinking.
ASIDE_S = .25, 18.  # Seconds in which that is put right, and more for each metre off.
SQUARE, BEHIND = math.radians(20), .03  # How well the jaws must face the way, and how near be to the piece, to go on pushing.
AT_EDGE = .025  # Metres from the hand to the nearest edge of a piece that it is about to push.
UPRIGHT = math.radians(12)
REST_OFF = .010  # Metres. A hand that rests with the piece this near to over its goal goes down at once and steers it there on the way.
LOWER_SPEED = .045  # Metres a second: the most that a piece from there sinks, as those that are let down from the usual height.
SLANT = math.radians(3)  # A stroke that leads farther past the goal than this goes round something.
TRIES, WINNERS = 6, 2  # Ways carried out at most, and how many must work before the shortest of them is taken.
LOST = .03  # Metres that a carried piece is from its place in the shut jaws, touching neither, to count as dropped at once. ``carry`` allows 10 mm in the end.
ENDED = ('retract', 'rest', 'view', 'hold')  # Phases after the work is done.


def start_command(trial, command, target, goal, own):
    """Turn an episode that ``Slot`` just set to a kept state into one for this command and target. Returns it.

    ``own`` says that this is what the episode was about already. Then the piece's starting place stays, from which a push is measured.
    """
    demo, recorder = trial.demo, trial.demo.recorder
    now = np.asarray(demo.world.poses(), float)
    first = trial.first if own else None
    demo.scene = planner.Scene(demo.scene.parts, now, demo.scene.walls)
    demo.command = recorder.command = trial.command = command
    demo.target = recorder.target = target
    demo.plan = dict(goal=None if goal is None else np.asarray(goal, float))
    demo.cloud = planner.surface_points(demo.scene.parts[target])
    if not own:
        demo.start = now[target].copy()
    recorder.start = now
    recorder.touched_piece = recorder.touched_target = recorder.pinched = 0
    recorder.touching = {int(link) for link, body, *_ in demo.world.current_arm_contacts() if body == target + 1}
    recorder.support.clear()
    recorder.new_hold()
    trial.goal, trial.first = goal, demo.centre() if first is None else first
    if command == 'view':
        demo.plan.update(wrist=planner.WristViewAside(demo.arm, demo.scene), fovy=planner.camera_fovy(demo.arm))
    return trial


def hand_way(arm, joints):
    """Metres that the hand travels through these joints, with its turns."""
    sites = [arm.site(q) for q in joints]
    return float(sum(np.linalg.norm(b[:3] - a[:3]) + LEVER * turn_between(a[3:], b[3:]) for a, b in zip(sites, sites[1:])))


def attitude(arm, joints):
    """``(heading, pitch, tilt)`` of the hand as ``Arm.ik`` takes them, and its angle to upright."""
    turn = rotation(arm.site(joints)[3:])
    axis = arm.bend(joints)
    pitch = math.atan2(np.cross([0., 0., 1.], turn[:, 2]) @ axis, turn[2, 2])
    level = arm.lean(joints, pitch).T @ turn
    return math.atan2(level[1, 0], level[0, 0]), pitch, math.acos(np.clip(turn[2, 2], -1., 1.))


def ways(arm, start, speed, end, limits, free, last=False, quick=False, ramps=grasping.QUICK):
    """Smooth ways from ``start`` at ``speed`` to the joints ``end``, as ``(length, rise, way)``, shortest first.

    Straight, bending down to the end from ever higher, or in an arc over what lies between. ``free(q, u)`` tells
    whether the arm may be at ``q`` after the share ``u`` of the way. ``last``: the way ends at a piece.
    ``quick``: the hand gets going at once, with the ``ramps`` of ``quick_way``.
    """
    found, sites = [], [arm.site(start)[:3], arm.site(end)[:3]]
    routes = [(0., [start, end])]
    for rise in RISES[1:]:
        above = move_hand(arm, end, (0., 0., rise))
        if above is not None:
            routes.append((rise, [start, np.r_[above, end[5]], end]))
        raised = move_hand(arm, start, (0., 0., rise))
        if raised is not None:  # Straight up before anything else, for a hand between pieces.
            routes.append((rise, [start, np.r_[raised, start[5]], end]))
        top = max(sites[0][2], sites[1][2]) + rise
        first, second = move_hand(arm, start, (0., 0., top - sites[0][2])), move_hand(arm, end, (0., 0., top - sites[1][2]))
        if first is not None and second is not None:
            routes.append((rise, [start, np.r_[.8 * first + .2 * second, .7 * start[5] + .3 * end[5]], np.r_[.15 * first + .85 * second, end[5]], end]))
    for rise, points in routes:
        places = [arm.site(q)[:3] for q in points]
        turns, moves = [np.abs(b - a)[:5].max() for a, b in zip(points, points[1:])], [np.linalg.norm(b - a) for a, b in zip(places, places[1:])]
        share = np.maximum(np.maximum(turns, .02) / max(sum(turns), .02), .15)
        jaws = .4 * abs(end[5] - start[5])
        seconds = max(leg_seconds(sum(turns), sum(moves), last), jaws) * share / share.sum()
        way = quick_way(arm, points, speed, seconds, jaws, ramps=ramps) if quick else smooth_way(points, speed, seconds)
        way = np.clip(way, limits[:, 0], limits[:, 1])
        steps = np.unique(np.linspace(0, len(way) - 1, 26).astype(int))
        if all(free(way[i], (i + 1) / len(way)) for i in steps) and arm.passes_itself([start, *way[steps]]):
            found.append((hand_way(arm, [start, *way[steps]]), rise, way))
    return sorted(found, key=lambda row: row[0])


class Going(grasping.Early):
    """One way to go on, carried out in ``trial``, an episode that stands where the other hand was."""

    def __init__(self, trial, toward=None, pressed=False):
        super().__init__(trial, trial.demo.arm.site(trial.demo.recorder.request) if toward is None else toward, pressed)
        others = self.demo.scene.others(self.demo.target)
        self.others = cKDTree(others)
        self.pieces = cKDTree(np.vstack([others, self.demo.scene.clouds[self.demo.target]]))
        self.rests = self.stands and self.ramps is not grasping.EARLY  # ``stands`` also covers a free hand under way, which gets going at once as well. Letting go asks whether it really rests.
        self.hangs = self.rests and self.held()  # The piece was in the resting hand already when this began.

    @classmethod
    def ready(cls, *args, **kwargs):
        """A new one whose hand is where it is told to be, or trails it no more than usual. Plans are made and carried out from there."""
        going = cls(*args, **kwargs)
        if going.stuck:
            going.recorder.phase = 'let up'
            going.let_up()
        return going

    def play(self, way):
        for self.recorder.request in way:
            self.recorder.tick()

    def carried_out(self, kind, act, **report):
        """Run ``act``, which returns the recorder's verdict, and report on it."""
        recorder, demo = self.recorder, self.demo
        try:
            success, measured = act()
            report.update({key: value if isinstance(value, (bool, list, str)) else float(value) for key, value in measured.items()})
            report.update(success=bool(success), why=None if success else measured.get('failure', 'the check did not pass'))
        except planner.NoPlan as error:
            return dict(report, kind=kind, success=False, no_plan=True, why=f'no plan: {error}')
        except demo_recorder.Failed as error:
            report.update(success=False, why=str(error))
        return self.judged(dict(report, kind=kind))

    def judged(self, report):
        """Add the camera's check and the way's length, both over the planner's own part only."""
        rows = self.recorder.observations[self.seen:]
        report['camera_overlap_mm'] = float(self.arm.camera.overlap([row[3][4] for row in rows], [row[4] for row in rows], self.demo.scene.parts) * 1e3)
        if report['success'] and report['camera_overlap_mm'] > demo_recorder.CAMERA_OVERLAP_MM:
            report.update(success=False, why='camera passed through a piece')
        report['behind_deg'] = self.recorder.behind(self.from_tick)
        if report['success'] and report['behind_deg'] > demo_recorder.BEHIND_DEG:
            report.update(success=False, why='a joint did not follow its order')
        work = [row[2] for row in rows if row[1] not in ENDED]
        report['length_mm'] = hand_way(self.arm, work[::3] + work[-1:]) * 1e3 if work else 0.
        return report


# --- view -----------------------------------------------------------------------------------------------------------

def look_at(arm, centre, fovy, limits, near, distance=None):
    """The joints nearest to ``near`` from which ``centre`` is in the middle of the picture, or None. The jaws are closed.

    ``distance`` in metres, or any within ``VIEW_AT``.
    """
    q, scale = np.asarray(near, float)[:5].copy(), 1 / VIEW_EFFORT
    rest = q.copy()

    def missing(q):
        seen = planner.image_position(arm.site(np.r_[q, CLOSED], 'wrist_cam'), centre, fovy)
        return None if seen is None else np.array(seen)
    for _ in range(40):
        seen = missing(q)
        if seen is None:
            return None
        goal = np.array([.5, .5, distance or np.clip(seen[2], *VIEW_AT)])
        off = (seen - goal) * [1., 1., 5.]
        if np.abs(off).max() < 2e-3:
            return np.r_[q, CLOSED] if (q > limits[:5, 0] + .01).all() and (q < limits[:5, 1] - .01).all() else None
        slope = np.empty((3, 5))
        for joint in range(5):
            moved = q.copy()
            moved[joint] += 1e-4
            there = missing(moved)
            if there is None:
                return None
            slope[:, joint] = (there - seen) * [1., 1., 5.] / 1e-4
        used = [0, 1] if distance is None and VIEW_AT[0] < seen[2] < VIEW_AT[1] else [0, 1, 2]
        a = slope[used] * scale
        step = scale * (np.linalg.pinv(a, rcond=1e-2) @ (slope[used] @ (q - rest) - off[used])) + rest - q  # Least effort from ``rest``, not from here.
        q = q + step * min(1., .25 / max(np.abs(step).max(), 1e-9))
    return None


class View(Going):
    def off_centre(self, q):
        seen = planner.image_position(self.arm.site(q, 'wrist_cam'), self.demo.centre(), self.demo.plan['fovy'])
        return 1. if seen is None else max(abs(seen[0] - .5), abs(seen[1] - .5))

    def looks(self):
        """Ways to joints that see the piece well, shortest first, as ``(length, rise, way, end)``. Raises ``NoPlan``."""
        arm, demo, start, limits = self.arm, self.demo, self.recorder.request.copy(), self.trial.limits
        centre, fovy = demo.centre(), demo.plan['fovy']
        turn = turned_by(math.atan2(centre[1], centre[0]), math.atan2(*arm.site(start)[:2][::-1]))
        nears = [start[:5] + [pan, 0., 0., *shift] for shift in ((0, 0), (0, .4), (0, -.4), (.35, 0), (-.35, 0), (.35, .6), (-.35, -.6), (-.35, .6), (.35, -.6)) for pan in (0., turn)]  # Of the wrist's bend and roll.
        there = arm.ik([*centre[:2] * (1 - .02 / np.linalg.norm(centre[:2])), centre[2] + .06], math.atan2(centre[1], centre[0]), arm.home)
        nears += [near for near in (there,) if near is not None]  # For a hand far away or turned aside: right over the piece.
        ends = []
        for near in nears:
            for distance in (None, .078, .09, .105, .125) if np.array_equal(near[3:], start[3:5]) or near is there else (None, .085, .11):
                end = look_at(arm, centre, fovy, limits, near, distance)
                if end is not None and not any(np.abs(end - other).max() < .03 for other in ends):
                    ends.append(end)
        if not ends:
            raise planner.NoPlan('no joints from which the piece is in the middle')
        ends = [end for end in ends if not arm.hits(end, self.pieces) and arm.camera_clear([end], self.pieces)]
        if not ends:
            raise planner.NoPlan('arm would hit a piece')
        seen = demo.plan['wrist'].each_pixels([(end, demo.scene.poses) for end in ends], demo.target)
        ends = [end for end, pixels in zip(ends, seen) if pixels >= VIEW_ROOM * planner.VIEW_PIXELS]
        if not ends:
            raise planner.NoPlan('piece is hidden or too small')
        ends = sorted(ends, key=lambda end: hand_way(arm, [start, end]))[:8]
        close, tight = arm.hits(start, self.pieces), arm.hits(start, self.pieces, touch=True)  # The engine tells whether a hand this near gets away without touching anything.
        free = lambda q, u: (u < FREE_AFTER and (tight or close and not arm.hits(q, self.pieces, touch=True))
                             or not arm.hits(q, self.pieces)) and (u < FREE_AFTER and close or arm.camera_clear([q], self.pieces))
        found = [(*way, end) for end in ends for way in ways(arm, start, self.speed, end, limits, free)[:2]]
        if not found:
            raise planner.NoPlan('no free way')
        return sorted(found, key=lambda row: row[0])

    def go(self, way):
        self.recorder.phase = 'approach'
        self.play(way)
        self.recorder.phase = 'view'
        self.recorder.hold(VIEW_HOLD)
        return self.demo.view_result()


def views(begin, **_):
    first = View.ready(begin())
    if first.touches:
        yield dict(kind='look', success=False, no_plan=True, why='no plan: the arm touches a piece already'), first
        return
    if np.abs(first.speed).max() < .02 and first.off_centre(first.recorder.request) < .03:
        yield dict(kind='look', success=False, no_plan=True, why='no plan: the piece is in the middle already'), first
        return
    try:
        plans = first.looks()
    except planner.NoPlan as error:
        yield dict(kind='look', success=False, no_plan=True, why=f'no plan: {error}'), first
        return
    yield from shortest(plans, lambda: View.ready(begin()), lambda going, plan: going.carried_out('look', lambda: going.go(plan[2]), bend_mm=plan[1] * 1e3, way_s=len(plan[2]) * DT))


def shortest(plans, make, act):
    """Carry out ``plans``, whose first entry is the least length each can have, until no other can beat the best."""
    best, won = None, 0
    for tried, plan in enumerate(plans):
        if tried == TRIES or won == WINNERS or best and plan[0] * 1e3 >= best[0]['length_mm']:
            break
        going = make()
        report = act(going, plan)
        if not report['success']:
            yield report, going
            if grasping.jammed(report):
                break
            continue
        won += 1
        if best is None or report['length_mm'] < best[0]['length_mm']:
            best, other = (report, going), best
        else:
            other = report, going
        if other:
            yield other
    if best:
        yield best


# --- place ----------------------------------------------------------------------------------------------------------

class Place(Going):
    not_steered, steered = 'it does not carry the piece down', False  # Until ``carry`` has decided.
    watching, along = False, None  # ``along``: metres that each piece has come along in the hand so far.
    onward, asked, tips, shaken, swings = None, (), None, '', 2  # Where a lift ends that riders interrupt; at which of ``shake_off.RIDES`` it was tried to tip them off; and what came of that.

    def __init__(self, trial, toward=None, pressed=False):
        super().__init__(trial, toward, pressed)
        self.known, self.found = [], []  # What ``frees`` found, when the same way was carried out before and now.
        self.aim = trial.goal  # Where the piece is let go. It may roll or topple from there to where it stays.

    def fit(self, obstacles, option, joints, as_recorded=False):
        """Only grasps with which the goal can be reached."""
        grasp = super().fit(obstacles, option, joints, as_recorded)
        if grasp is None:
            return None
        before, lift, demo = self.arm.site(np.r_[grasp['grip'], CLOSED]), self.arm.site(np.r_[grasp['lift'], CLOSED]), self.demo
        piece = demo.scene.poses[demo.target]
        lifted = np.r_[piece[:3] + lift[:3] - before[:3], piece[3:]]
        return grasp if any(planner.carry_path(self.arm, lift, grasp['heading'], grasp['pitch'], lifted, demo.cloud, self.trial.goal, np.r_[grasp['lift'], CLOSED], slanted=slanted)
                            for slanted in ((False, True) if self.arm.slanted else (False,))) else None

    def finish(self):
        """After ``pick``, which replaces the recorder's: carry the piece to the goal."""
        self.watch_company()
        self.demo.pick()
        self.demo.plan['goal'] = np.asarray(self.trial.goal, float)
        self.speed = np.zeros(6)
        return self.carry()

    def watch_company(self):
        """End the try as soon as another piece has come along too far. That way only grows, so ``place_result`` would refuse whatever follows."""
        if self.watching or self.arm.lessons:  # There the report says what the check found at the end.
            return
        self.watching, recorder, target = True, self.recorder, self.demo.target
        tick, seen, self.along = recorder.tick, max(0, self.seen - 1), np.zeros(len(self.demo.scene.parts))

        def watched():
            nonlocal seen
            tick()
            rows = recorder.observations[seen:]
            if len(rows) > 1:
                self.along = self.along + planner.carried_along([row[3][4] for row in rows], [row[4] for row in rows], target)
                seen += len(rows) - 1
                if np.delete(self.along, target).max(initial=0.) > planner.CARRIED_ALONG:
                    raise demo_recorder.Failed('another piece came along')
        recorder.tick = watched

    def laden(self):
        """Whether the lift has to stop because the piece can be freed from what rides on it right now. Asked at every tick, it looks when the riders have come some way, and only while the jaws alone carry the piece."""
        if self.along is None or self.onward is None:
            return False
        far = np.delete(self.along, self.demo.target).max(initial=0.)
        due = next((way for way in shake_off.RIDES if far > way and way not in self.asked), None)
        if due is None or not self.hangs_free():
            return False
        self.asked = *self.asked, due
        return self.frees(self.onward)

    def hangs_free(self):
        links, rests = self.recorder.carriers()
        return set(planner.FINGERS) <= links and rests <= grasping.RESTS

    def frees(self, onward):
        """Look for a way to tip the riders off and go on to the joints ``onward``, and keep it in ``self.tips``. The engine carries each out from here and is then put back."""
        if self.known:  # The same way up to here was carried out before.
            self.tips, self.shaken = self.known.pop(0)
        else:
            self.tips, self.shaken = self.tipped(onward)
        self.found.append((self.tips, self.shaken))
        return self.tips is not None

    def tipped(self, onward):
        """``frees`` without the memory: the orders or None, and what came of it."""
        demo, recorder = self.demo, self.recorder
        world, clouds, target = recorder.world, [planner.surface_points(part) for part in demo.scene.parts], demo.target
        poses = np.asarray(world.poses(), float)
        riders = shake_off.riding(clouds, poses, demo.scene.poses, target)
        if not riders:
            return None, ''
        points = [shake_off.at(cloud, pose) for cloud, pose in zip(clouds, poses)]
        others = cKDTree(np.vstack([cloud for i, cloud in enumerate(points) if i != target and i not in riders] or [np.full((1, 3), 9.)]))
        left = planner.CARRIED_ALONG - self.along[riders].max()
        tipping = shake_off.Tipping(self.arm, recorder.request, self.trial.limits, poses[target], points[target], np.array([planner.box_centre(points[i]) for i in riders]), others, left)
        state, speed = world.save(), (recorder.request - recorder.requested[-2]) / DT
        tips, told = None, 'no way to tip it'
        for way in tipping.ways():
            tips, told = shake_off.tried(world, clouds, target, riders, self.along, way, speed, np.asarray(onward, float))
            world.reset(state)
            world.configure_impulse_ledger()
            if tips is not None:
                break
        return tips, told

    def free_it(self):
        self.play(self.tips)

    def lift(self, joints, speed=None, rows=()):
        self.onward = np.r_[joints, CLOSED]
        super().lift(joints, speed, rows)
        self.onward = None

    def lost(self, before):
        """Whether the carried piece is out of the shut jaws, which were to keep it at ``before`` in the gripper's frame. They do not get it back."""
        return not self.recorder.touching and np.linalg.norm(self.demo.in_hand() - before) > LOST

    def run(self, kind, skip=(), plan=None, height=None):
        report = super().run(kind, skip, plan, height)
        return report if report.get('no_plan') else self.judged(report)

    def meets(self, points):
        """Whether another piece is nearer to one of ``points`` than a carried piece may come."""
        return planner.any_within(self.others, points, PIECE_ROOM)

    def carries(self):
        """Ways to bring the held piece over the goal, lowest first, as ``(rise, way, down, heading)``. Raises ``NoPlan``."""
        found, why = self.ways_over()
        if not found and why == JAMMED:  # Near its base the hand gets past the arm's shoulder only from some turns on; often a few degrees are missing.
            for size in TURNS_MORE:
                for extra in (size, -size):
                    if found := self.ways_over(extra)[0]:
                        found = self.ways_over(math.copysign(size + TURN_ROOM, extra))[0] or found
                        break
                if found:
                    break
        self.demo.lean = 0.
        if not found and self.arm.slanted and (found := self.ways_over(slanted=True)[0]):
            self.demo.lean = attitude(self.arm, np.asarray(self.demo.world.joints(), float))[1]
        if not found:
            raise planner.NoPlan(why)
        return found

    def ways_over(self, extra=0., slanted=False):
        """``carries`` with the hand turned by ``extra`` radians more, or ``slanted`` to the end; and why there are none."""
        arm, demo, recorder = self.arm, self.demo, self.recorder
        real, start, goal = np.asarray(demo.world.joints(), float), recorder.request.copy(), np.asarray(self.aim, float)
        site, piece = arm.site(real), demo.pose
        heading, pitch, _ = attitude(arm, real)
        points = demo.points()
        in_hand, low = (points - site[:3]) @ rotation(site[3:]), points[:, 2].min()

        def held(q):
            there = arm.site(q)
            return in_hand @ rotation(there[3:]).T + there[:3]
        far = np.linalg.norm(demo.resting_centre()[:2] - goal)
        found, why, jammed = [], 'goal is out of reach with the piece as held', False
        least = max(0., TABLE_Z + CRUISE - low) if far > .015 else 0.
        for rise in dict.fromkeys(max(rise, least) for rise in RISES):
            up = np.r_[0., 0., rise]
            path = planner.carry_path(arm, np.r_[site[:3] + up, site[3:]], heading, pitch, np.r_[piece[:3] + up, piece[3:]], demo.cloud, goal, start, extra, slanted)
            above = arm.ik(site[:3] + up, heading, start, pitch)
            if path is None or above is None:
                continue
            across, down, turned = path
            if demo.area:
                down = self.onto_pile(down, held)
            level = np.vstack([np.r_[above, CLOSED], across])
            length = np.linalg.norm(np.diff([arm.site(q)[:3] for q in level], axis=0), axis=1).sum()
            seconds = max(LEAST_S, length / .05 if length > .1 else 2 * math.sqrt(length / .1), abs(extra) / TURN_MORE_RATE)
            up_s = 1.5 * math.sqrt(rise / .05)
            lead = round(.5 * up_s / DT) if rise > SMALL_RISE else 0  # Upward first, then upward and across together. A hand on its way across does not stop for the last bit.
            lengths = np.linalg.norm(np.diff([arm.site(q)[:3] for q in level], axis=0), axis=1)
            whole = quick_way(arm, level, np.zeros(6) if lead else self.speed, np.maximum(np.maximum(lengths / .05, abs(extra) / TURN_MORE_RATE / len(lengths)), DT), ramps=self.ramps) if self.stands else follow(level, np.zeros(6) if lead else self.speed, seconds)
            whole = np.vstack([np.repeat(level[:1], lead, 0), whole]) if lead else whole
            fade = np.minimum(1., np.arange(1, len(whole) + 1) * DT / min(len(whole) * DT, max(up_s, min(.5, seconds))))
            way = whole + np.outer(1 - fade ** 3 * (10 - 15 * fade + 6 * fade * fade), start - level[0])
            if lead:
                u = np.minimum(1., np.arange(1, len(way) + 1) * DT / .4)
                way += np.outer(.4 * (u - u ** 3 * (6 - 8 * u + 3 * u * u)), self.speed)
            way[:, 5] = CLOSED
            if start[5] > CLOSED and arm.shut_again_s:  # Jaws that had begun to open close again smoothly.
                left = np.maximum(0., 1 - np.arange(1, len(way) + 1) * DT / arm.shut_again_s)
                way[:, 5] += (start[5] - CLOSED) * left * left * (3 - 2 * left)
            way = np.clip(way, self.trial.limits[:, 0], self.trial.limits[:, 1])
            shown = [way[i] for i in np.unique(np.linspace(FREE_AFTER * len(way), len(way) - 1, 20).astype(int))]
            if any(arm.hits(q, self.others, touch=True) or self.meets(held(q)) for q in shown):
                why = 'a piece is in the way'
            elif not arm.passes_itself([*shown, *down[::10], *down[-1:]]):
                why, jammed = JAMMED, True
            elif not arm.camera_clear([*shown, *down[-1:]], self.others):
                why = 'camera would pass through a piece'
            elif down and (arm.hits(np.r_[down[-1][:5], arm.opened], self.others, touch=True) or self.meets(held(down[-1]))):
                why = 'no room at the goal'
            else:
                found.append((rise, way, down, turned))
        return found, JAMMED if jammed and not arm.lessons else why

    def onto_pile(self, down, held):
        """``down`` as far as nothing is in the way; the piece is let go there and falls the rest. ``held(q)``: its points in the hand at ``q``."""
        for number, q in enumerate(down):
            if self.arm.hits(np.r_[q[:5], self.arm.opened], self.others, touch=True) or self.meets(held(q)):
                return down[:number]
        return down

    def way_down(self, down):
        """The orders to the table along ``down``, which begins above the goal. It sinks from the first moment, as in recordings; what the hand is off is put right meanwhile."""
        seconds, aside = max(.5, 2 * math.sqrt(len(down) * .002 / .05)), self.recorder.request - down[0]
        if self.hangs and len(down) > 1:  # At once and at the speed of a piece on its way down in recordings: a policy that carries out half a second of a soft start hangs there for ever.
            peak = grasping.PEAK[0], max(LOWER_SPEED, 1.875 * len(down) * .002 / seconds)
            way = quick_way(self.arm, np.asarray(down, float), self.speed, np.full(len(down) - 1, seconds / (len(down) - 1)), peak=peak, ramps=grasping.EARLY)
        else:
            way = follow([down[0], *down], self.speed, seconds)
        off = np.linalg.norm(self.demo.resting_centre()[:2] - np.asarray(self.aim, float))
        aside_s = min(.6 * len(way) * DT, ASIDE_S[0] + ASIDE_S[1] * off)  # Early: a policy that carries out half a second must not be low and still off.
        u = np.minimum(1., np.arange(1, len(way) + 1) * DT / aside_s)
        return np.clip(way + np.outer(1 - u ** 3 * (10 - 15 * u + 6 * u * u), aside), self.trial.limits[:, 0], self.trial.limits[:, 1])

    def slants(self, down):
        """Why a piece that is a little off its goal cannot be steered there while it goes on down, but has to stop above the goal first. None if it can."""
        arm, demo = self.arm, self.demo
        off, height = np.linalg.norm(demo.resting_centre()[:2] - np.asarray(self.aim, float)), len(down) * .002
        hands = [arm.site(q)[2] for q in (self.recorder.q[-1], self.recorder.q[-min(len(self.recorder.q), round(.05 / DT))])]
        if (hands[1] - hands[0]) / .05 < SINKS and not (self.hangs and off <= REST_OFF):
            return 'the hand does not sink'
        if off > SLANT_OFF or height < SLANT_LEAST + SLANT_PER * off:
            return 'too little height for that distance'
        site = arm.site(np.asarray(demo.world.joints(), float))
        in_hand, way = (demo.points() - site[:3]) @ rotation(site[3:]), self.way_down(down)
        shown = way[np.unique(np.linspace(0, len(way) - 1, 25).astype(int))]
        sites = [arm.site(q) for q in shown]
        pieces = [in_hand @ rotation(there[3:]).T + there[:3] for there in sites]
        if any(arm.hits(q, self.others, touch=True) for q in shown) or any(self.meets(piece) for piece in pieces):
            return 'a piece is in the slanted way'
        return None if arm.camera_clear([*shown], self.others) else 'camera would pass through a piece'

    def carry(self, plan=None):
        self.watch_company()
        recorder, demo = self.recorder, self.demo
        if self.along is not None and self.tips is None and self.hangs_free() and self.frees(recorder.request.copy()):
            recorder.phase = 'transport'
            self.play(self.tips)
            plan, self.speed = None, np.zeros(6)
        rise, way, down, heading = plan or self.carries()[0]
        before = demo.in_hand()
        height = len(down) * .002
        trivial = not rise and np.abs(way[-1] - way[0]).max() < .02
        over = np.linalg.norm(demo.resting_centre()[:2] - np.asarray(self.aim, float)) < OVER_GOAL
        self.not_steered = None if (over or trivial) and not rise else 'it has to rise' if rise else self.slants(down)  # Why it does not go down from the first moment.
        if self.not_steered is None and down and not self.arm.lessons and not self.arm.passes_itself([self.recorder.request, *self.way_down(down)[::25]]):
            self.not_steered = 'hand has to turn past the arm first'
        self.steered = self.not_steered is None
        if self.not_steered:
            recorder.phase = 'transport'
            for recorder.request in way:
                recorder.tick()
                if not self.arm.lessons and self.lost(before):
                    raise demo_recorder.Failed('piece was dropped')
            recorder.hold(.1 if self.arm.lessons else .3)
            self.speed = np.zeros(6)
        if np.linalg.norm(demo.in_hand() - before) > .01:
            if self.tips is not None and self.swings and self.hangs_free():  # A piece that was tipped may swing in the jaws once the hand leans otherwise. It is carried on as it hangs then.
                self.swings -= 1
                return self.carry()
            raise demo_recorder.Failed('piece was dropped')

        def lower(stop):
            if not down:
                return stop()
            for recorder.request in self.way_down(down):
                recorder.tick()
                if stop():
                    return True
            return False
        return self.set_down(lower, heading)

    def set_down(self, lower, heading, wait=None):
        """The recorder's own ending, judged over the planner's part: pieces that came along earlier were not its doing."""
        recorder, judge = self.recorder, self.demo.place_result

        def place_result(first):
            whole, recorder.observations = recorder.observations, recorder.observations[self.seen - 1:]
            try:
                return judge(first)
            finally:
                recorder.observations = whole
        self.demo.place_result = place_result
        return self.demo.set_down(lower, heading, wait)

    def let_go_here(self):
        """The piece lies at the goal and the hand is still at it.

        Time that the hand has rested there already counts as the recordings' wait before the jaws open, and jaws that are
        opening go on. Otherwise a policy that carries out the first half second of every plan would wait for ever.
        """
        recorder = self.recorder
        if self.stuck:  # It presses the piece onto the table: the order comes back while the jaws open, not before.
            recorder.phase = 'release'
            left = min(1., (self.arm.opened - recorder.request[5]) / (self.arm.opened - CLOSED - .05))
            recorder.move([np.r_[np.asarray(self.demo.world.joints(), float)[:5], max(self.arm.opened, recorder.request[5])]], max(.2, .8 * left))
            self.stuck = False
            return self.set_down(lambda stop: False, attitude(self.arm, recorder.request)[0], 0.)
        heading, _, _ = attitude(self.arm, recorder.request)
        wait = SET_DOWN_S if self.arm.lessons else SET_DOWN_SLOW_S
        if not self.rests:
            return self.set_down(lambda stop: self.play(follow([recorder.request], self.speed, .3)), heading, 0. if recorder.request[5] > CLOSED + .05 else wait)
        q = np.asarray(recorder.q[-round(wait / DT):], float)
        moved = np.abs(q - q[-1]).max(1) > RESTS
        rested = (len(q) if not moved.any() else int(np.argmax(moved[::-1]))) * DT
        return self.set_down(lambda stop: False, heading, 0. if recorder.request[5] > CLOSED + .05 else max(0., wait - rested))


def at_goal(going, up=.001):
    """Whether the piece is where it belongs, its lowest point within ``up`` of the table."""
    demo = going.demo
    return np.linalg.norm(demo.resting_centre()[:2] - going.trial.goal) <= AT_GOAL and -.001 <= demo.points()[:, 2].min() - TABLE_Z <= up


def missed(going, report):
    """Where to let go instead, if the piece came to rest beside the goal and nothing else was wrong: as far on the other side. Else None."""
    demo = going.demo
    if going.arm.lessons or demo.area or report['success'] or 'goal_error_mm' not in report or going.recorder.phase != 'rest':
        return None
    if not demo_recorder.GOAL_MM < report['goal_error_mm'] < MISSED * 1e3 or abs(report['height_mm']) > 1 or report['rest_motion_mm'] > .5 or going.recorder.touching or report['carried_along_mm'] > planner.CARRIED_ALONG * 1e3:
        return None
    return np.asarray(going.aim, float) + going.trial.goal - demo.resting_centre()[:2]


def places(begin, pressed=False, lifted=False, closing=False, tries=3, toward=None, **_):
    first = begin()
    first = (Place if first.demo.arm.lessons else Place.ready)(first, toward, pressed)
    if at_goal(first, (RELEASE_STILL if first.rests else RELEASE_UP) if pressed else .001):
        if not first.recorder.touching and not pressed:
            yield dict(kind='let go', success=False, no_plan=True, why='no plan: the piece is at its goal already'), first
            return
        report = first.carried_out('let go', first.let_go_here)
        yield report, first
        if report['success']:
            return
        first = Place.ready(begin(), toward, pressed)
    elif first.stuck:
        first.recorder.phase = 'let up'
        first.let_up()
    if pressed:
        try:
            plans = first.carries()
        except planner.NoPlan as error:
            yield dict(kind='carry', success=False, no_plan=True, why=f'no plan: {error}'), first
            plans = []
        for plan in plans[:3]:
            going = Place.ready(begin(), toward, pressed)
            report = going.carried_out('carry', lambda: going.carry(plan), bend_mm=plan[0] * 1e3)
            yield report, going
            if report['success']:
                return
    if not lifted:  # Letting go up in the air to grasp it again would be no way to go on.
        for report, going in grasping.corrections(begin, first.toward, tries, pressed, closing, make=Place):
            yield report, going
            if report['kind'] in AIMED and (aim := missed(going, report)) is not None:  # The same once more, and let go where it then falls to the goal.
                again = Place(begin(), first.toward, pressed)
                again.aim, again.known = aim, going.found
                report = again.run(report['kind'], plan={key: value for key, value in going.demo.plan.items() if key != 'goal'})
                yield report, again
                if report['success']:
                    return


# --- push -----------------------------------------------------------------------------------------------------------

class Push(Going):
    def let_up(self, meanwhile=True):
        """A standing hand takes its order back during the first moments of its way, instead of before it."""
        super().let_up(meanwhile)

    def play(self, way):
        ahead, self.ahead = self.ahead, np.zeros(6)
        for tick, order in enumerate(way):
            left = max(0., 1 - (tick + 1) * DT / LET_UP_QUICK_S)
            self.recorder.request = order + ahead * left * left * (3 - 2 * left)
            self.recorder.tick()

    def stroke_height(self):
        """Height of the grasp site at which ``push_stroke`` pushes this piece."""
        return planner.stroke_height(self.demo.points())

    def low(self, points):
        """Whether the hand is down beside the piece. Strokes begin at its edge, which in a large piece is far from its middle: a hand on its way down there would be sent up again."""
        hand = self.arm.site(np.asarray(self.demo.world.joints(), float))
        return grasping.low_beside(hand, points) or bool(hand[2] - points[:, 2].max() < grasping.LOW and np.linalg.norm(points[:, :2] - hand[:2], axis=1).min() < AT_EDGE)

    def go_on(self, stroke=None):
        """The stroke that begins right here, or None if the closed jaws are not square behind the piece.

        Straight at the goal with the jaws' broad side, or as ``stroke`` does it: that may lead aside, or push with the
        narrow side. Without it a hand that stands where such a stroke begins would be sent there again and again.
        """
        arm, demo, joints, goal = self.arm, self.demo, self.recorder.request.copy(), np.asarray(self.trial.goal, float)
        site, z, centre = arm.site(joints), self.stroke_height(), demo.centre()[:2]
        heading, _, tilt = attitude(arm, joints)
        aim, beside = (goal, .8) if stroke is None else (np.asarray(stroke['aim'], float), .5)
        left = aim - centre
        way = math.atan2(*left[::-1])
        ahead, side = np.array([math.cos(way), math.sin(way)]), np.array([-math.sin(way), math.cos(way)])
        face = arm.site(np.asarray(demo.world.joints(), float))
        face = face[:2] + (rotation(face[3:]) @ planner.JAW_FACE)[:2]  # Of the real hand: while it pushes, its order runs some millimetres ahead into the piece.
        if joints[5] > CLOSED + .1 or tilt > UPRIGHT or not -.003 < site[2] - z < .006:
            return None
        facing = [way + quarter * math.pi / 2 for quarter in (1, -1)] if stroke is None else [stroke['heading']]
        if min(abs(turned_by(heading, turn)) for turn in facing) > SQUARE or abs(side @ (centre - face)) > beside * demo_recorder.SLID_OFF:
            return None
        rows = demo.points()[:, :2] - face
        before = rows[np.abs(rows @ side) < (.01 if abs(math.sin(heading - way)) > .7 else .005)]  # What the jaws would meet: in a hollow that lies behind the piece's outermost edge.
        gap = ((before if len(before) else rows) @ ahead).min()
        room = -.004 if site[2] - z < .0015 else .001  # A hand too high must have room to come down behind the piece.
        if not room < gap < BEHIND or np.linalg.norm(left) < (demo_recorder.PUSH_DONE if stroke is None else .003):
            return None
        there = arm.ik([*site[:2], z], heading, joints)
        return None if there is None else dict(aim=aim, heading=heading, path=[np.r_[there, CLOSED]])

    def strokes_from_above(self, points, centre, start, goal, far):
        """As ``strokes``, for a hand that is not down beside the piece: as recordings begin a push. Each is a group of its own, the least turn first."""
        obstacles, rows = grasping.Obstacles(self.demo.scene, self.demo.target), []
        for quarter in (1, 0, -1, 2):
            stroke = planner.next_stroke(self.arm, points, centre, goal, (self.arm.home, start), self.pieces, quarters=(quarter,))
            if stroke is None:
                continue
            begin = dict(site=self.arm.site(stroke['path'][0])[:3], up=(0., 0., 1.), at=stroke['path'][0][:5], opened=CLOSED, heading=stroke['heading'], pitch=0.)
            found = grasping.recorded_way(self.arm, obstacles, begin, start, self.speed, self.trial.limits, self.stands, self.near, self.ramps, room=planner.Room(self.pieces.data) if self.arm.lessons else None)
            if found is not None:
                rows.append((far, 'as recorded', dict(stroke, first_part=found[1]), found[0]))
        if not rows:
            raise planner.NoPlan('no free way to a stroke')
        slant = lambda row: abs(turned_by(math.atan2(*(row[2]['aim'] - centre[:2])[::-1]), math.atan2(*(goal - centre[:2])[::-1])))
        now = self.arm.site(start)[3:]
        turn = lambda row: grasping.turn_between(now, self.arm.site(row[2]['path'][0])[3:])
        return [[row] for row in sorted(rows, key=lambda row: (max(0., slant(row) - SLANT), turn(row)))]  # Straight at the goal before round something, then the least turn.

    def strokes(self):
        """Ways to go on as ``(least length, kind, stroke, way or None)``, in groups: a later one is only for when an earlier one fails.

        Going on comes first, then what stays on the table. The hand does not rise there only to stand better. Raises ``NoPlan``.
        """
        arm, demo, start, goal = self.arm, self.demo, self.recorder.request.copy(), np.asarray(self.trial.goal, float)
        points, centre = demo.points(), demo.centre()
        far, on_table, above = float(np.linalg.norm(goal - centre[:2])), [], []
        if far <= .008:  # As near as the recorder's check asks for.
            raise planner.NoPlan('the piece is at its goal already')
        if not self.touches and not self.low(points):
            try:
                return self.strokes_from_above(points, centre, start, goal, far)
            except planner.NoPlan:  # Not as recordings begin; perhaps from here.
                pass
        here, last = self.go_on(), []
        if start[5] < CLOSED + .05 and attitude(arm, start)[2] < UPRIGHT:
            stroke, shift = demo.again(goal)
            if stroke is not None and shift is not None:
                on_table.append((hand_way(arm, [start, *shift]) + far, 'along the table', stroke, shift))
            elif stroke is not None:  # As between two strokes of a recording: straight up and down again behind the piece. For when nothing smaller works.
                last = [(far, 'up and down', stroke, None)]
        site_now, tight = arm.site(start)[:3], arm.hits(start, self.pieces, touch=True)  # As behind a piece it has just pushed.

        def free_to(end):
            there = arm.site(end)[:3]

            def free(q, u):
                if u < FREE_AFTER and (tight or self.touches):
                    return True
                site = arm.site(q)[:3]  # Near both ends the fingers may brush loose pieces, as they may in recordings.
                soft = np.linalg.norm(site - site_now) < SOFT_START or np.linalg.norm(site - there) < SOFT_END
                return not arm.hits(q, self.pieces, touch=bool(soft)) and arm.camera_clear([q], self.pieces)
            return free
        room = planner.Room(self.pieces.data) if arm.lessons else None
        for quarter in (1, -1, 0, 2):
            stroke = planner.next_stroke(arm, points, centre, goal, (start, arm.home), self.pieces, quarters=(quarter,))
            if stroke is not None:
                found = ways(arm, start, self.speed, stroke['path'][0], self.trial.limits, free_to(stroke['path'][0]), last=True, quick=self.stands, ramps=self.ramps)
                for length, rise, way in [row for row in found if room is None or room.kept(arm, [start, *row[2][::25], stroke['path'][0]])][:3]:
                    (above if rise else on_table).append((length + far, 'from above' if rise else 'straight', stroke, way))
        slanted = lambda row: abs(turned_by(math.atan2(*(row[2]['aim'] - centre[:2])[::-1]), math.atan2(*(goal - centre[:2])[::-1]))) > SLANT
        if not self.touches and not all(slanted(row) for row in on_table + above):  # Recordings push straight at the goal wherever they can.
            on_table, above = ([row for row in rows if not slanted(row)] for rows in (on_table, above))
        here = here or next((begun for row in sorted(on_table + above, key=lambda row: row[0]) if (begun := self.go_on(row[2])) is not None), None)
        groups = [[(far, 'go on', here, None)] if here else [], *(sorted(rows, key=lambda row: row[0]) for rows in (on_table, above)), last]
        if not any(groups):
            raise planner.NoPlan('no free way to a stroke')
        return [rows for rows in groups if rows]

    def go(self, kind, stroke, way):
        demo, recorder = self.demo, self.recorder
        demo.plan = dict(stroke, goal=np.asarray(self.trial.goal, float))
        speed = 0.
        if kind == 'go on':
            moving = (self.arm.site(recorder.request + self.speed * .01)[:2] - self.arm.site(recorder.request)[:2]) / .01
            speed = float(np.clip(np.linalg.norm(moving), 0., demo_recorder.SLIDE_SPEED))

        def reach():
            if kind == 'along the table':
                recorder.phase = 'realign'
                points = [recorder.request.copy(), *way]
                lengths = np.linalg.norm(np.diff([self.arm.site(q)[:2] for q in points], axis=0), axis=1)
                seconds = lengths.sum() / demo_recorder.SHIFT_SPEED
                self.play(quick_way(self.arm, points, self.speed, np.maximum(lengths / demo_recorder.SHIFT_SPEED, DT), seconds, ramps=self.ramps) if self.stands else follow(points, self.speed, max(.8, seconds)))
            elif kind == 'go on':
                if self.ahead.any():
                    self.play(np.repeat(recorder.request[None], round(LET_UP_QUICK_S / DT), 0))
            elif kind == 'up and down':
                demo.leave()
                demo.phase('approach').move([stroke['above']], 1.5, run_on=.3 * self.arm.lessons)
                demo.phase('descend').move(stroke['path'][:1], 1.5, run_on=.05 * self.arm.lessons)
                demo.stand(.2)
            else:
                recorder.phase = 'approach'
                first_part = stroke.get('first_part', len(way))
                self.play(way[:first_part])
                if first_part < len(way):
                    recorder.phase = 'descend'
                    self.play(way[first_part:])
                demo.stand(.2)
        success, report = demo.push(reach, speed, self.trial.first)
        if success and demo.first_idle:  # Coming back for it later does not make that a way to push, whether the hand passed the piece or got stuck on it.
            success, report = False, dict(report, failure='the first stroke did not move the piece')
        return success, dict(report, **demo.surroundings())


def pushes(begin, pressed=False, over_first=False, **_):
    """``over_first`` tries the ways over the piece before those along the table; else a hand rises only if nothing stays down."""
    first, why = Push.ready(begin()), None
    if pressed and first.recorder.request[5] > CLOSED + .05:
        why = 'the jaws hold the piece'
    elif first.demo.target not in first.touches and not first.low(first.demo.points()) and planner.covered(first.demo.scene, first.demo.target):  # Not a push under way, nor between two strokes: a piece that slides against another may get a little under it, and stopping there helps nobody. The check judges the end.
        why = 'something lies on top of the piece'
    else:
        try:
            groups = first.strokes()
        except planner.NoPlan as error:
            why = error
    if why:
        yield dict(kind='push', success=False, no_plan=True, why=f'no plan: {why}'), first
        return
    if over_first:
        rank = {'go on': 0, 'along the table': 2, 'straight': 2, 'up and down': 3}
        groups = sorted(groups, key=lambda plans: rank.get(plans[0][1], 1))
    for plans in groups:
        worked = False
        for report, going in shortest(plans, lambda: Push.ready(begin()), lambda going, plan: going.carried_out(plan[1], lambda: going.go(*plan[1:]), way_s=0. if plan[3] is None else len(plan[3]) * DT)):
            yield report, going
            worked = report['success']
        if worked:
            return


def grasps(begin, pressed=False, closing=False, tries=4, toward=None, **_):
    trial = begin()
    toward = trial.demo.arm.site(trial.demo.recorder.request) if toward is None else toward
    for report, going in grasping.corrections(begin, toward, tries, pressed, closing):
        yield Going.judged(going, report) if not report.get('no_plan') else report, going


def walled_in(scene, spot):
    """Whether a spot on the table is on the same side of every wall as their middle."""
    if not scene.walls:
        return True
    middle = np.mean([wall[0][:2] for wall in scene.walls], 0)
    for centre, half, turn in scene.walls:
        across = rotation(turn)[:2, int(half[1] < half[0])]  # A wall is thinner than it is long.
        if (np.subtract(spot, centre[:2]) @ across) * ((middle - centre[:2]) @ across) < 0:
            return False
    return True


def places_free(scene, target, purpose, rng, count, apart_from=None, away=(.15, .26)):
    """Up to ``count`` goals for ``purpose``, place or push, on the table within reach, by the recorder's rules and in random order. ``away``: metres from the robot, for places.

    A place goal is one that ``planner.plan_place`` could choose: ``CLOSE_SHARE`` of them right beside other pieces, the rest
    clear of them, and ``OUTSIDE`` beyond the pile's walls, as in recordings. A push goal keeps ``PUSH_GAP``.
    None lies within ``GOALS_APART`` of another or of the goal ``apart_from``.
    """
    cloud, centre, others = scene.clouds[target], scene.centre(target)[:2], scene.others(target)
    reach = np.linalg.norm(cloud - planner.box_centre(cloud), axis=1).max()  # In every direction, as a placed piece may tip over.
    tree, found = cKDTree(others[others[:, 2] < TABLE_Z + .05][:, :2] if purpose == 'place' else others[:, :2]), []
    for _ in range(count):
        outside = purpose == 'place' and rng.random() < OUTSIDE and bool(scene.walls)
        beside = not outside and rng.random() < planner.CLOSE_SHARE
        for tries in range(400):
            if purpose == 'place':
                a, r = rng.uniform(-math.pi / 2, math.pi / 2), rng.uniform(*away)
                goal = r * np.array([math.cos(a), math.sin(a)])
                gap = tree.query(goal)[0]
                fits = reach + .005 < gap <= reach + planner.CLOSE if beside and tries < 200 else gap > max(.03, reach + planner.CLOSE)
                good = fits and np.linalg.norm(goal - centre) > .05 and walled_in(scene, goal) != outside
            else:
                a, way = rng.uniform(-math.pi, math.pi), rng.uniform(planner.PUSH[0], planner.PUSH_NEAR)
                goal = centre + way * np.array([math.cos(a), math.sin(a)])
                good = .15 <= np.linalg.norm(goal) <= .25 and abs(math.atan2(goal[1], goal[0])) < planner.AZIMUTH
                good = good and tree.query(cloud[::3, :2] + goal - centre)[0].min() >= planner.PUSH_GAP
            if good and all(np.linalg.norm(goal - other) > GOALS_APART for other in (*found, *([apart_from] if apart_from else ()))):
                found.append(goal)
                break
    return [goal.tolist() for goal in found]


def pushes_around(scene, target, rng, apart=math.radians(110), between=math.radians(60), behind=0.):
    """Goals for pushing ``target`` to sides as different as there is room for: two that lie ``apart`` as seen from it, and a third at least ``between`` from both if there is one. None if there are no two.

    With ``behind`` nothing may lie within so many metres of where a finger comes down for the stroke, so far behind the piece as well.
    """
    cloud, centre, others = scene.clouds[target], scene.centre(target)[:2], scene.others(target)
    tree, angles, goals = cKDTree(others[:, :2]), [], []
    for a, way in zip(rng.uniform(-math.pi, math.pi, 300), rng.uniform(planner.PUSH[0], planner.PUSH_NEAR, 300)):
        ahead = np.array([math.cos(a), math.sin(a)])
        goal = centre + way * ahead
        if behind and tree.query(centre - ahead * (((centre - cloud[:, :2]) @ ahead).max() + behind))[0] < behind:
            continue
        if .15 <= np.linalg.norm(goal) <= .25 and abs(math.atan2(goal[1], goal[0])) < planner.AZIMUTH and tree.query(cloud[::3, :2] + goal - centre)[0].min() >= planner.PUSH_GAP:
            angles.append(a)
            goals.append(goal.tolist())
    if not goals:
        return []
    angles = np.array(angles)
    away = np.abs((angles[:, None] - angles[None] + math.pi) % (2 * math.pi) - math.pi)
    pairs = np.argwhere(np.triu(away >= apart))
    if not len(pairs):
        return []
    one, two = pairs[rng.integers(len(pairs))]  # Any of them, so that not always the two most extreme sides are asked for.
    third = np.minimum(away[one], away[two])
    chosen = [one, two] + ([int(third.argmax())] if third.max() >= between else [])
    return [goals[i] for i in chosen]


def pushes_apart(scene, target, hand, own, rng, most=4, between=math.radians(60), fits=math.radians(40)):
    """Goals for pushing ``target`` in clearly different directions, at least ``between`` apart, one of which suits a hand at ``hand``: that lies behind the piece for it.

    ``own`` is taken as well, or None. A hand right above the middle suits none better than another. [] if there are not two, or none that suits.
    """
    cloud, centre, others = scene.clouds[target], scene.centre(target)[:2], scene.others(target)
    turned = lambda a, b: np.abs((np.asarray(a) - b + math.pi) % (2 * math.pi) - math.pi)
    bearing = lambda way: math.atan2(way[1], way[0])
    tree, angles, goals = cKDTree(others[:, :2]) if len(others) else None, [], []
    for a, way in zip(rng.uniform(-math.pi, math.pi, 400), rng.uniform(planner.PUSH[0], planner.PUSH_NEAR, 400)):
        goal = centre + way * np.array([math.cos(a), math.sin(a)])
        if .15 <= np.linalg.norm(goal) <= .25 and abs(bearing(goal)) < planner.AZIMUTH and (tree is None or tree.query(cloud[::3, :2] + goal - centre)[0].min() >= planner.PUSH_GAP):
            angles.append(a)
            goals.append(goal.tolist())
    chosen = [] if own is None else [(bearing(np.subtract(own, centre)), [float(v) for v in own])]
    if np.linalg.norm(centre - hand[:2]) > .005:
        ahead = bearing(centre - hand[:2])
        if not any(turned(a, ahead) <= fits for a, _ in chosen):
            suit = [i for i, a in enumerate(angles) if turned(a, ahead) <= fits and all(turned(a, b) >= between for b, _ in chosen)]
            if not suit:
                return []
            chosen.append((angles[suit[0]], goals[suit[0]]))
    while goals and len(chosen) < most:  # Then always the direction farthest from all that are taken.
        room = np.min([turned(angles, b) for b, _ in chosen], 0) if chosen else np.full(len(angles), math.pi)
        if room.max() < between:
            break
        chosen.append((angles[int(room.argmax())], goals[int(room.argmax())]))
    return [goal for _, goal in chosen] if len(chosen) > 1 else []


COMMANDS = dict(view=views, place=places, push=pushes, grasp=grasps)


def goings(command, begin, **state):
    """Everything tried for ``command`` as ``(report, going)``, the one to take last if any worked.

    ``begin()`` gives a fresh episode, prepared by ``start_command``. ``state`` may tell what a kept state cannot:
    ``pressed``, whether both jaws press on the target, ``lifted``, whether nothing else carries it, ``closing``, whether
    the other hand meant to close its jaws right now, and ``toward``, where it was heading.
    """
    return COMMANDS[command](begin, **state)
