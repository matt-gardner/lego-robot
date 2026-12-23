"""One closed-loop attempt in the physics engine, started like a recording and judged by the recorder's own checks.

Whoever chooses the motion only sends joint targets, 30 a second. This module steps the engine, watches for
the outcome to hold for as long as the recorder requires, and keeps how far a failed attempt came. A success
means the outcome was reached and held; recordings are judged once, after the arm has gone home, so a push
that a later stroke would have spoiled still counts here.
"""
import math

import numpy as np

from so101 import arm_planner as planner
from so101.demo_recorder import DT, FPS, Demonstration, engine

HOLD_TICKS = dict(view=round(1. / DT), grasp=round(1.4 / DT), place=round(1. / DT), push=round(1. / DT))
LIFTED = .01
SETTLE_S = .5  # As in Demonstration.run.


class RecordedPlayer:
    """Stands in for a policy when testing everything else: sends the recording's own targets, 30 a second."""

    def __init__(self, trajectory):
        ticks, requested = trajectory.observation_ticks, trajectory['requested_joint_targets_rad']
        self.path, self.seen = requested[np.minimum(ticks, len(requested) - 1)], 0

    def observe(self, joints, **_):
        self.seen += len(joints)

    def targets(self):
        return self.path[np.minimum(np.arange(self.seen - 1, self.seen + 49), len(self.path) - 1)]


def next_frame_tick(frames):
    """The control tick at which the recorder takes observation number ``frames``, counted from zero."""
    return math.ceil(frames / FPS / DT - 1e-6)


class PolicyTrial:
    """``observe`` returns what has been measured since the last call; ``run`` executes targets until the next one."""

    def __init__(self, arm, trajectory, limit_s=None):
        engine(trajectory.doc['engine'], trajectory.folder.parents[2] / 'engine')
        command = trajectory.command
        self.command, self.goal = command['phrase'], command['goal_xy']
        scene = planner.Scene(trajectory.pile.part_bytes, np.asarray(trajectory['body_poses_xyz_wxyz'][0]), trajectory.static_boxes)
        plan = dict(goal=self.goal)
        if self.command == 'view':
            wrist = planner.WristView(arm, scene)
            plan.update(wrist=wrist, fovy=float(wrist.model.cam_fovy[wrist.camera]))
        self.start(Demonstration(arm, scene, self.command, command['target_index'], plan), np.asarray(arm.world.arm_limits(), float))
        # The scripted start is not the policy's: the pile settles while the jaw opens or closes. Old view recordings
        # call their approach 'settle' too, so never replay more than the recorder's own half second.
        settle = min(int(np.flatnonzero(trajectory['tick_phase'] != 'settle')[0]), round(SETTLE_S / DT))
        for request in trajectory['requested_joint_targets_rad'][:settle]:
            self._tick(request)
        while len(self.demo.recorder.requested) != round(self.demo.recorder.observations[-1][0] / DT):
            self._tick(self.demo.recorder.request)
        self.begin(limit_s or max(1.5 * len(trajectory['tick_phase']) * DT, 5.))

    def start(self, demo, limits):
        self.demo, self.limits, self.sent, self.clipped = demo, limits, 0, 0

    def begin(self, limit_s):
        """Hand control over: what happened so far is not the policy's doing."""
        recorder = self.demo.recorder
        recorder.phase = 'move'
        self.last_tick = len(recorder.requested) + round(limit_s / DT)
        self.first = self.demo.centre()
        self.opened, self.before, self.success, self.report, self.failure = None, None, None, {}, None
        self.lifted = self.best_off_centre = self.best_goal_error = None
        self.most_lift = 0.

    def observe(self):
        """New observations as arrays, including the target last applied before each. Joints are in radians."""
        recorder = self.demo.recorder
        rows, self.sent = recorder.observations[self.sent:], len(recorder.observations)
        time, _, q, arm, bodies = zip(*rows)
        ticks = np.rint(np.asarray(time) / DT).astype(int)
        applied = [recorder.applied[tick - 1] if tick else np.full(6, np.nan) for tick in ticks]
        return dict(time_s=np.asarray(time), joints=np.asarray(q, float), arm_poses=np.asarray(arm, float), body_poses=np.asarray(bodies, float),
                    previous_applied=np.asarray(applied, float))

    def _tick(self, request):
        self.demo.recorder.request = np.asarray(request, float)
        self.demo.recorder.tick()

    def run(self, targets):
        """Join ``targets`` (one per frame, the first for now) by straight lines. Returns False once the outcome is decided."""
        targets = np.asarray(targets, float)
        if targets.ndim != 2 or targets.shape[1] != 6 or len(targets) < 2 or not np.isfinite(targets).all():
            raise ValueError('expected at least two finite joint targets')
        inside = np.clip(targets, self.limits[:, 0], self.limits[:, 1])
        self.clipped += int((inside != targets).any(1).sum())
        recorder = self.demo.recorder
        for here, there in zip(inside[:-1], inside[1:]):
            start, end = len(recorder.requested), next_frame_tick(len(recorder.observations))
            for tick in range(start, end):
                self._tick(here + (there - here) * (tick - start) / (end - start))
                if self.failure is None and self.command == 'view' and recorder.touched_piece:
                    self.failure = 'touched a piece'
                if self.failure is None and self.command == 'push' and recorder.pinched:
                    self.failure = 'pinched the piece instead of pushing it'
            self._judge()
            if self.success is None and self.failure is None and self.opened is None and len(recorder.requested) >= self.last_tick:
                self.failure = 'time limit'  # A window that is already open may finish.
            if self.success or self.failure:
                self.success = bool(self.success)
                return False
        return True

    def _supported(self):
        """Whether the piece rests on the table or on a piece that was not lifted, as the recorder's hold check sees it."""
        me, now = self.demo.target + 1, self.demo.world.poses()
        others = [int(a) + int(b) - me for a, b, gap, *_ in self.demo.world.current_contacts() if me in (int(a), int(b)) and gap <= 1e-4]
        return any(not 0 < body <= len(now) or now[body - 1][2] - self.demo.recorder.start[body - 1][2] < LIFTED for body in others)

    def _achieved(self):
        """Whether the outcome holds right now, as far as one frame can tell."""
        demo, recorder = self.demo, self.demo.recorder
        lift = float(demo.pose[2] - demo.start[2])
        if lift > self.most_lift and recorder.touching and not self._supported():  # Tipping a piece up is not lifting it.
            self.most_lift = lift
        if self.command == 'view':
            seen = planner.image_position(demo.arm.site(recorder.q[-1], 'wrist_cam'), demo.centre(), demo.plan['fovy'])
            off = 1. if seen is None else max(abs(seen[0] - .5), abs(seen[1] - .5))
            self.best_off_centre = min(off, 1. if self.best_off_centre is None else self.best_off_centre)
            return off <= .15
        if self.command == 'grasp':
            slipped = self.opened is not None and np.linalg.norm(demo.in_hand() - self.before) > .002
            return lift >= LIFTED and bool(recorder.touching) and not slipped and not (self.opened is not None and recorder.supported)
        goal, centre = np.asarray(self.goal), demo.pose if self.command == 'place' else demo.centre()
        error = float(np.linalg.norm(centre[:2] - goal))
        self.best_goal_error = min(error, math.inf if self.best_goal_error is None else self.best_goal_error)
        if self.command == 'push':
            return error <= .008 and np.linalg.norm(centre[:2] - self.first[:2]) >= .01 and not recorder.touching
        height = float(demo.points()[:, 2].min() - planner.TABLE_Z)
        crept = self.opened is not None and np.linalg.norm(demo.pose[:3] - self.before[:3]) > .0005
        return self.most_lift >= LIFTED and error <= .01 and abs(height) <= .001 and not recorder.touching and not crept

    def _judge(self):
        """Open a measuring window when the outcome first holds, and let the recorder's check decide once it lasted long enough."""
        demo, recorder = self.demo, self.demo.recorder
        achieved, now = self._achieved(), len(recorder.requested)
        if not achieved:
            if self.opened is not None:
                self.opened, recorder.phase = None, 'move'
                recorder.observations = [(t, 'move' if phase == 'view' else phase, *rest) for t, phase, *rest in recorder.observations]
            return
        if self.opened is None:
            self.opened = now
            recorder.phase = dict(view='view', grasp='hold').get(self.command, 'rest')
            recorder.supported = 0
            recorder.support.clear()
            self.before = demo.in_hand() if self.command == 'grasp' else demo.pose
        elif now - self.opened >= HOLD_TICKS[self.command]:
            good, self.report = (demo.view_result() if self.command == 'view' else demo.grasp_result(self.before) if self.command == 'grasp'
                                 else demo.place_result(self.before) if self.command == 'place' else demo.push_result(self.first))
            if good:
                self.success = True
            else:
                self.opened, recorder.phase = None, 'move'
                recorder.observations = [(t, 'move' if phase == 'view' else phase, *rest) for t, phase, *rest in recorder.observations]

    def outcome(self):
        """The verdict and, whatever it is, how far the attempt came. Lengths are in millimetres."""
        demo, recorder = self.demo, self.demo.recorder
        measured = {key: float(value) for key, value in self.report.items()}
        progress = dict(touched_target_ticks=int(recorder.touched_target), most_lift_mm=self.most_lift * 1e3, simulated_s=len(recorder.requested) * DT, clipped_targets=self.clipped)
        if self.best_off_centre is not None:
            progress['best_off_centre'] = self.best_off_centre
        if self.best_goal_error is not None:
            centre = demo.pose if self.command == 'place' else demo.centre()
            progress.update(best_goal_error_mm=self.best_goal_error * 1e3, final_goal_error_mm=float(np.linalg.norm(centre[:2] - np.asarray(self.goal)) * 1e3),
                            moved_mm=float(np.linalg.norm(demo.centre()[:2] - self.first[:2]) * 1e3), pinched_ticks=int(recorder.pinched))
        stage = 'succeeded' if self.success else 'lifted the piece' if self.most_lift >= LIFTED else 'touched the piece' if recorder.touched_target else 'never touched the piece'
        return dict(success=bool(self.success), failure=self.failure, furthest=stage, measured=measured, progress=progress)
