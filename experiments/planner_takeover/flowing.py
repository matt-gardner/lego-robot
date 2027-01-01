"""Grasps without waiting: the way flows into closing, and closing into the lift.

Recordings stand 0.6 s at the piece before the jaws move (two rounds of taking out the last error, then a soft start), corrections 0.35 s; a policy that sees a standing hand learns to stand on (31 Dec).
Here the jaws begin to close ``AHEAD`` s before the hand has arrived, get going within ``START_S``, and the last error of the arm is taken out while they close. ``AFTER_S``: seconds held with the order to close all the way before the lift.
"""
import numpy as np

from so101 import grasp_continuation as grasping
from so101.demo_recorder import CLOSED, DT

AHEAD, START_S, STOP_S, CLOSES_S, LEAD_AFTER, LEAD_S, LEAD = .12, .10, .20, .80, .08, .20, .03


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

    def close_along(self, arrive, points):
        """The arm's orders ``arrive`` (what is left of its way), and at the same time the jaws and the last millimetres down along ``points``; meanwhile the arm's remaining error is taken out."""
        recorder = self.recorder
        points = np.vstack(points)
        length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        end, measured = points[0][:5].copy(), np.zeros(5)
        base, asks = np.zeros(5), len(arrive) + round(LEAD_AFTER / DT)
        recorder.phase = 'close'
        for tick, share in enumerate(course(CLOSES_S)):
            now = np.array([np.interp(share * length[-1], length, column) for column in points.T])
            if tick == asks:
                measured = np.clip(recorder.request[:5] - np.asarray(self.demo.world.joints())[:5], -LEAD, LEAD)
            u = min(1., max(0., (tick - asks) * DT / LEAD_S))
            here = arrive[tick][:5] + now[:5] - end if tick < len(arrive) else now[:5]
            recorder.request = np.r_[here + base + measured * u * u * (3 - 2 * u), now[5]]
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
        self.lift(plan['lift'])

    def carry_on(self):
        recorder = self.recorder
        if recorder.request[5] < CLOSED + .02 or self.speed[5] < -grasping.CLOSING or self.pressed:
            return super().carry_on()
        joints = recorder.request.copy()
        self.close_along([], [joints, np.r_[joints[:5], CLOSED]])
        raised = next((q for d in grasping.LIFTS if (q := grasping.move_hand(self.arm, joints, (0., 0., d))) is not None), None)
        if raised is None:
            raise grasping.demo_recorder.Failed('cannot rise any further')
        turn = grasping.rotation(self.arm.site(joints)[3:])
        self.demo.plan = dict(heading=float(np.arctan2(turn[1, 0], turn[0, 0])), pitch=0.)
        self.lift(raised)


class Flowing(Flow, grasping.Sinking):
    pass


class FlowingHeld(Flowing):
    after_s = .15


class FlowingAsBefore(Flowing):
    after_s = .3


KINDS = dict(as_before=grasping.Sinking, held3=FlowingAsBefore, held15=FlowingHeld, held0=Flowing)
