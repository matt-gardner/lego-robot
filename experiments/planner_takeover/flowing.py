"""Grasps without waiting: the way flows into closing, and closing into the lift.

Recordings stand 0.6 s at the piece before the jaws move (two rounds of taking out the last error, then a soft start), corrections 0.35 s; a policy that sees a standing hand learns to stand on (31 Dec).
Here nothing waits for a fixed time: the arm's last error is taken out as it arrives, the jaws begin the moment the hand is within ``NEAR`` of the grasp, and get going within ``START_S``. They don't begin earlier: closing while still going down is
what the policy's empty closings look like (a2941810, 31 Dec 16:35Z; recordings made before that began ``AHEAD`` s too early). ``after_s``: seconds held with the order to close all the way before the lift.
"""
import numpy as np

from so101 import grasp_continuation as grasping
from so101.demo_recorder import CLOSED, DT

AHEAD, START_S, STOP_S, CLOSES_S, LEAD_S, LEAD = .12, .10, .20, .80, .20, .03  # AHEAD: of the way's end that ``close_along`` plays itself.
PUSHES = .003  # Metres that any piece may move before the jaws close: the audit's rules "moves another" and "early".
NEAR, GAIN = (.002, np.radians(3.)), .02  # Metres and radians from the grasp at which the jaws begin; share of the arm's error added to its order every tick.


def course(seconds, start=START_S, stop=STOP_S):
    """Shares of a way after each tick: speeds up within ``start``, brakes within ``stop``, even between."""
    t = np.arange(1, round(seconds / DT) + 1) * DT
    speed = np.minimum(1., np.minimum(t / start, np.maximum(0., (seconds - t) / stop)))
    speed = speed * speed * (3 - 2 * speed)
    along = np.cumsum(speed)
    return along / along[-1]


class Flow:
    """For a ``Continuation``: put before it among the bases."""
    after_s = 0.

    def before_closing(self):
        """Called once the hand is there, before the jaws move. May raise ``Failed``: the next grasp is then tried."""

    def arrive(self, end, most=.30):
        """After the way: the arm's orders lead by what it is still off, more every tick, until the hand is within ``NEAR`` of joints ``end``. No fixed wait: it goes on as soon as it is there."""
        recorder, there, lead = self.recorder, self.arm.site(end), np.zeros(5)
        base = recorder.request.copy()
        for _ in range(round(most / DT)):
            joints = np.asarray(self.demo.world.joints(), float)
            now = self.arm.site(joints)
            if np.linalg.norm(now[:3] - there[:3]) < NEAR[0] and grasping.turn_between(now[3:], there[3:]) < NEAR[1]:
                break
            lead = np.clip(lead + GAIN * (end[:5] - joints[:5]), -LEAD, LEAD)
            recorder.request = np.r_[base[:5] + lead, base[5]]
            recorder.tick()
        return lead

    def close_along(self, arrive, points):
        """The arm's orders ``arrive`` (what is left of its way); once the hand is there, the jaws and the last millimetres down along ``points``, while the rest of the arm's error is taken out."""
        recorder = self.recorder
        points = np.vstack(points)
        length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        for order in arrive:
            recorder.request = order
            recorder.tick()
        end = np.r_[points[0][:5], recorder.request[5]]
        lead = self.arrive(end) if len(arrive) else recorder.request[:5] - points[0][:5]
        rest = np.clip(points[0][:5] - np.asarray(self.demo.world.joints(), float)[:5], -LEAD, LEAD)
        if len(arrive):
            self.before_closing()
        recorder.phase = 'close'
        for tick, share in enumerate(course(CLOSES_S)):
            now = np.array([np.interp(share * length[-1], length, column) for column in points.T])
            u = min(1., tick * DT / LEAD_S)
            recorder.request = np.r_[now[:5] + lead + rest * u * u * (3 - 2 * u), now[5]]
            recorder.tick()
        recorder.hold(self.after_s)

    def pick(self):
        demo, plan, recorder = self.demo, self.demo.plan, self.recorder
        recorder.phase, before = 'approach', np.array(demo.pose[:3])
        way = np.array(plan['way'], float)
        left = np.maximum(0., 1 - np.arange(1, len(way) + 1) * DT / grasping.LET_UP_QUICK_S)
        way = way + np.outer(left * left * (3 - 2 * left), self.ahead)
        early = min(round(AHEAD / DT), len(way))
        for tick, order in enumerate(way[:len(way) - early]):
            if tick == plan.get('first_part'):
                recorder.phase = 'descend'
            recorder.request = order
            recorder.tick()
        self.pushed = float(np.linalg.norm(demo.pose[:3] - before))
        opened, near = way[-1][5] if len(way) else plan['opened'], min(plan['opened'], plan['meets'] + .05)
        self.close_along(way[len(way) - early:], [np.r_[plan['at'], opened], np.r_[plan['at'], near], np.r_[plan['grip'], plan['meets']], np.r_[plan['grip'], CLOSED]])
        self.lift_as_planned()

    def carry_on(self):
        recorder = self.recorder
        if recorder.request[5] < CLOSED + .02 or self.speed[5] < -grasping.CLOSING or self.pressed:
            return super().carry_on()
        joints = recorder.request.copy()
        self.close_along([], [joints, np.r_[joints[:5], CLOSED]])
        rows = self.straight_up(joints, grasping.LIFTS)
        raised = rows[-1] if rows else next((q for d in grasping.LIFTS if (q := grasping.move_hand(self.arm, joints, (0., 0., d))) is not None), None)
        if raised is None:
            raise grasping.demo_recorder.Failed('cannot rise any further')
        turn = grasping.rotation(self.arm.site(joints)[3:])
        self.demo.plan = dict(heading=float(np.arctan2(turn[1, 0], turn[0, 0])), pitch=0.)
        self.lift(raised, rows=rows)


class KeepsOthers(Flow):
    """Gives a grasp up as soon as the audit's rule "moves another", or "early" for a pushed told piece, is broken (next_set_audit.py), so that the next one is tried instead of finishing a motion that is refused afterwards."""

    def before_closing(self):
        demo = self.demo
        before, now = np.asarray(self.recorder.observations[self.seen - 1][4], float), np.asarray(demo.world.poses(), float)
        moved = np.linalg.norm(now[:, :3] - before[:, :3], axis=1)
        if np.delete(moved, demo.target).max(initial=0.) > PUSHES:
            raise grasping.demo_recorder.Failed('moves another piece on its way')
        if moved[demo.target] > PUSHES:
            raise grasping.demo_recorder.Failed('pushes the piece on its way')


class Flowing(Flow, grasping.Sinking):
    pass


class FlowingHeld(Flowing):
    after_s = .15


class FlowingAsBefore(Flowing):
    after_s = .3


KINDS = dict(as_before=grasping.Sinking, held3=FlowingAsBefore, held15=FlowingHeld, held0=Flowing, arrived=Flowing)  # Since 16:45Z of 31 Dec all but the first begin to close on arrival.
