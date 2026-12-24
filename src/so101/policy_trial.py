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
OFFSET_S = .5
MEASURED = ('view', 'hold', 'rest')


class RecordedPlayer:
    """Stands in for a policy when testing everything else: sends the recording's own targets, 30 a second."""

    def __init__(self, trajectory):
        ticks, requested = trajectory.observation_ticks, trajectory['requested_joint_targets_rad']
        self.path, self.seen = requested[np.minimum(ticks, len(requested) - 1)], 0

    def observe(self, joints, **_):
        self.seen += len(joints)

    def targets(self):
        return self.path[np.minimum(np.arange(self.seen - 1, self.seen + 49), len(self.path) - 1)]


class StillPlayer:
    """Does nothing: keeps the target that was applied last. A start where this succeeds says nothing about a policy."""

    def observe(self, previous_applied, **_):
        self.held = getattr(self, 'held', previous_applied[-1])

    def targets(self):
        return np.repeat(self.held[None], 50, axis=0)


def next_frame_tick(frames):
    """The control tick at which the recorder takes observation number ``frames``, counted from zero."""
    return math.ceil(frames / FPS / DT - 1e-6)


def start_tick(trajectory, phase, offset_s=0., occurrence=0):
    """The observation tick nearest to ``offset_s`` seconds after a phase of the recording begins.

    ``occurrence`` counts the times that phase began; -1 is the last, such as the last stroke of a push.
    """
    phases, ticks = trajectory['tick_phase'], trajectory.observation_ticks
    begins = [i for i in range(len(phases)) if phases[i] == phase and (i == 0 or phases[i - 1] != phase)]
    try:
        wanted = begins[occurrence] + offset_s / DT
    except IndexError:
        raise ValueError(f"the recording begins {phase!r} {len(begins)} times; its phases are {list(dict.fromkeys(phases.tolist()))}") from None
    tick = int(ticks[np.abs(ticks - wanted).argmin()])
    if tick >= len(phases) or abs(tick - wanted) > 1 / FPS / DT:
        raise ValueError(f'{offset_s} s from {phase!r} is outside the recording')
    return tick


def recorded_success_tick(trajectory):
    """When a trial that moved exactly like this grasp recording would have ended as a success.

    That is earlier than the recording's end, which completes the whole lift before it holds. Taken from the saved
    poses at camera frames, where a trial is judged too.
    """
    if trajectory.command['phrase'] != 'grasp':
        raise ValueError('only for grasps so far')
    height, ticks = trajectory['body_poses_xyz_wxyz'][:, trajectory.command['target_index'], 2], trajectory.observation_ticks
    up = height - height[0] >= LIFTED
    for begin in np.flatnonzero(up & ~np.r_[False, up[:-1]]):
        end = int(np.searchsorted(ticks, ticks[begin] + HOLD_TICKS['grasp']))
        if end < len(ticks) and up[begin:end + 1].all():
            return int(ticks[end])
    raise ValueError('the recording never holds its piece raised for long enough')


class PolicyTrial:
    """``observe`` returns what has been measured since the last call; ``run`` executes targets until the next one.

    By default the policy starts where the recording does. ``late`` lets the recording's own targets run first, up to
    ``dict(phase=, offset_s=0, occurrence=0)`` as in ``start_tick``. The state there must equal the recording's. An
    optional ``joint_offset``, six radians, is then blended into the last ``OFFSET_S`` before the policy takes over, so
    that it starts slightly wrong. The outcome is judged over the whole episode, by the same checks.
    """

    def __init__(self, arm, trajectory, limit_s=None, late=None, build=None):
        """``build``, like a recording's ``engine`` entry, runs the trial in another engine build than the recording's own.

        The recording's targets then lead to a similar state, not to the recorded one, so nothing is compared.
        """
        self.own_build = build is None or (build['native_sha256'], build['settings']) == (trajectory.doc['engine']['native_sha256'], trajectory.doc['engine']['settings'])
        engine(build or trajectory.doc['engine'], trajectory.folder.parents[2] / 'engine')
        command = trajectory.command
        self.command, self.goal = command['phrase'], command['goal_xy']
        scene = planner.Scene(trajectory.pile.part_bytes, np.asarray(trajectory['body_poses_xyz_wxyz'][0]), trajectory.static_boxes)
        plan = dict(goal=self.goal)
        if self.command == 'view':
            plan.update(wrist=planner.WristViewAside(arm, scene), fovy=planner.camera_fovy(arm))
        self.start(Demonstration(arm, scene, self.command, command['target_index'], plan, saved=True), np.asarray(arm.world.arm_limits(), float))
        # The scripted start is not the policy's: the pile settles while the jaw opens or closes. Old view recordings
        # call their approach 'settle' too, so never replay more than the recorder's own half second.
        settle = min(int(np.flatnonzero(trajectory['tick_phase'] != 'settle')[0]), round(SETTLE_S / DT))
        for request in trajectory['requested_joint_targets_rad'][:settle]:
            self._tick(request)
        if late is None:
            while len(self.demo.recorder.requested) != round(self.demo.recorder.observations[-1][0] / DT):
                self._tick(self.demo.recorder.request)
            self.begin(limit_s or max(1.5 * len(trajectory['tick_phase']) * DT, 5.))
        else:
            self.replay_until(trajectory, **late)
            self.begin(limit_s or max(1.5 * (len(trajectory['tick_phase']) - self.late['tick']) * DT, 5.))

    def replay_until(self, trajectory, phase, offset_s=0., occurrence=0, joint_offset=None):
        """Run the recording's own targets up to its given moment, which must come out exactly as recorded."""
        recorder, tick = self.demo.recorder, start_tick(trajectory, phase, offset_s, occurrence)
        done, targets = len(recorder.requested), trajectory['requested_joint_targets_rad']
        shift = np.zeros(6) if joint_offset is None else np.asarray(joint_offset, float)
        if shift.shape != (6,) or not np.isfinite(shift).all():
            raise ValueError('joint_offset needs six finite numbers')
        blend = round(OFFSET_S / DT) if shift.any() else 0
        if tick - blend < done:
            raise ValueError('that start is too early; the pile is still settling')
        first, most_lift = self.demo.centre(), 0.
        for now in range(done, tick + 1):
            if self.own_build and now == tick - blend and not (
                    np.array_equal(recorder.q[-1], trajectory['tick_joint_positions_rad'][now])
                    and np.array_equal(recorder.dq[-1], trajectory['tick_joint_velocities_rad_s'][now])
                    and self._pieces_as_recorded(trajectory, now)):
                raise RuntimeError('the recording does not reproduce up to this start')
            if now == tick:
                break
            u = max(0., (now + 1 - (tick - blend)) / blend) if blend else 0.
            # Phases that a check measures belong to the policy's own attempt.
            recorder.phase = str(trajectory['tick_phase'][now])
            recorder.phase = 'move' if recorder.phase in MEASURED else recorder.phase
            frames = len(recorder.observations)
            self._tick(np.clip(targets[now] + shift * u * u * (3 - 2 * u), self.limits[:, 0], self.limits[:, 1]))
            if len(recorder.observations) > frames:
                most_lift = max(most_lift, self._lifted())
        self.late = dict(phase=phase, offset_s=offset_s, occurrence=occurrence, joint_offset=shift.tolist(), tick=tick, time_s=tick * DT,
                         remaining_s=(len(targets) - tick) * DT, first=first, most_lift=most_lift)

    def _pieces_as_recorded(self, trajectory, tick):
        """Pieces are recorded at camera frames only, so compare at the last one."""
        frame = int(np.searchsorted(trajectory.observation_ticks, tick, side='right')) - 1
        return np.array_equal(np.asarray(self.demo.recorder.observations[frame][4], float), trajectory['body_poses_xyz_wxyz'][frame])

    late = None

    def start(self, demo, limits):
        self.demo, self.limits, self.sent, self.clipped = demo, limits, 0, 0

    def begin(self, limit_s):
        """Hand control over. The recording's own motion before a late start counts toward the outcome, but not toward ``furthest``."""
        recorder = self.demo.recorder
        recorder.phase = 'move'
        self.last_tick = len(recorder.requested) + round(limit_s / DT)
        self.opened, self.before, self.success, self.report, self.failure = None, None, None, {}, None
        self.lifted = self.best_off_centre = self.best_goal_error = None
        self.first, self.most_lift = (self.demo.centre(), 0.) if self.late is None else (self.late['first'], self.late['most_lift'])
        if self.late is not None:
            recorder.touched_target = 0
            self.late.update(achieved_at_start=bool(self._achieved()), lift_at_handover_mm=self._lifted() * 1e3)  # A start this late may ask for nothing but holding still.

    def observe(self):
        """New observations as arrays, including the target last applied before each. Joints are in radians."""
        rows, self.sent = self.demo.recorder.observations[self.sent:], len(self.demo.recorder.observations)
        return self._arrays(rows)

    def newest(self, count):
        """The last ``count`` observations as from ``observe``, whether or not they were returned before."""
        return self._arrays(self.demo.recorder.observations[-count:])

    def _arrays(self, rows):
        recorder = self.demo.recorder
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
        return self.demo.recorder.carriers()[1] > .1

    def _lifted(self):
        """How far the piece is off its resting place in the hand; tipping it up is not lifting it."""
        demo = self.demo
        lift = float(demo.pose[2] - demo.start[2])
        return lift if lift > 0 and demo.recorder.touching and not self._supported() else 0.

    def _centre(self):
        """The point of the piece that belongs at the goal, as the recorder's check for this command takes it."""
        return self.demo.resting_centre() if self.command == 'place' else self.demo.centre()

    def _achieved(self):
        """Whether the outcome holds right now, as far as one frame can tell."""
        demo, recorder = self.demo, self.demo.recorder
        lift = float(demo.pose[2] - demo.start[2])
        self.most_lift = max(self.most_lift, self._lifted())
        if self.command == 'view':
            seen = planner.image_position(demo.arm.site(recorder.q[-1], 'wrist_cam'), demo.centre(), demo.plan['fovy'])
            off = 1. if seen is None else max(abs(seen[0] - .5), abs(seen[1] - .5))
            self.best_off_centre = min(off, 1. if self.best_off_centre is None else self.best_off_centre)
            return off <= .15
        if self.command == 'grasp':
            slipped = self.opened is not None and np.linalg.norm(demo.in_hand() - self.before) > .002
            return lift >= LIFTED and bool(recorder.touching) and not slipped and not (self.opened is not None and recorder.supported)
        goal, centre = np.asarray(self.goal), self._centre()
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
            recorder.new_hold()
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

    def now(self):
        """How the attempt stands at this moment, for logs and rewards. Lengths are in millimetres."""
        demo, recorder = self.demo, self.demo.recorder
        state = dict(lift_mm=self._lifted() * 1e3, touching=sorted(int(link) for link in recorder.touching), window_open=self.opened is not None)
        if self.command == 'view':
            seen = planner.image_position(demo.arm.site(recorder.q[-1], 'wrist_cam'), demo.centre(), demo.plan['fovy'])
            state['off_centre'] = None if seen is None else float(max(abs(seen[0] - .5), abs(seen[1] - .5)))
        elif self.command != 'grasp':
            state['goal_error_mm'] = float(np.linalg.norm(self._centre()[:2] - np.asarray(self.goal)) * 1e3)
        return state

    def outcome(self):
        """The verdict and, whatever it is, how far the attempt came. Lengths are in millimetres."""
        demo, recorder = self.demo, self.demo.recorder
        measured = {key: float(value) for key, value in self.report.items()}
        progress = dict(touched_target_ticks=int(recorder.touched_target), most_lift_mm=self.most_lift * 1e3, simulated_s=len(recorder.requested) * DT, clipped_targets=self.clipped,
                        camera_overlap_mm=demo.camera_overlap())  # Reported, but no reason to fail.
        if self.best_off_centre is not None:
            progress['best_off_centre'] = self.best_off_centre
        if self.best_goal_error is not None:
            progress.update(best_goal_error_mm=self.best_goal_error * 1e3, final_goal_error_mm=float(np.linalg.norm(self._centre()[:2] - np.asarray(self.goal)) * 1e3),
                            moved_mm=float(np.linalg.norm(demo.centre()[:2] - self.first[:2]) * 1e3), pinched_ticks=int(recorder.pinched))
        stage = 'succeeded' if self.success else 'lifted the piece' if self.most_lift >= LIFTED else 'touched the piece' if recorder.touched_target else 'never touched the piece'
        result = dict(success=bool(self.success), failure=self.failure, furthest=stage, measured=measured, progress=progress)
        if self.late is not None:
            result['late_start'] = {key: value for key, value in self.late.items() if key not in ('first', 'most_lift')} | dict(most_lift_before_mm=self.late['most_lift'] * 1e3)
        return result
