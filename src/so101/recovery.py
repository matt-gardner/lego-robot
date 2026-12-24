"""Recordings that begin with a policy's own motion near a piece and let the planner finish the command from there.

A rollout is what a policy trial saved: its channels, and the recording whose start it used. The policy's joint targets
are run again in the rollout's own engine build, which restores the moment exactly, contact memory included; saved
poses alone would not. The finished recording holds both parts, so it replays from its start like any other.
``prefix_ticks`` says where the planner took over, and training takes no labels from before that.
"""
import copy
import itertools
import math

import numpy as np
from scipy.spatial import cKDTree

from so101 import arm_planner as planner
from so101.demo_recorder import CAMERA_OVERLAP_MM, DT, Demonstration, Failed, Recorder, channels_sha256, document, engine

SOURCE = 'scripts/record_recoveries.py'
NEAR, STALLED_S, CLOSER, MOVED = .1, 1., .002, .001
EARLIEST_S = 1.  # After the policy began.
COAST_S = .5
SMOOTH = 15.  # rad/s^2.
WITHIN = dict(push=.008, place=.01)  # As in the recorder's checks.


class Refused(ValueError):
    """This moment gives no recovery recording; the message is the reason."""


def grip_gaps(arm, rollout, cloud, target):
    """Distance from the grip point to the nearest point of the piece at each observation."""
    gaps = []
    for q, bodies in zip(rollout['joint_positions_rad'], rollout['body_poses_xyz_wxyz']):
        pose = bodies[target]
        gaps.append(np.linalg.norm(cloud @ planner.rotation(pose[3:]).T + pose[:3] - arm.site(q)[:3], axis=1).min())
    return np.asarray(gaps)


def handovers(gaps, pieces, time, first, rng):
    """At most two ``(observation, kind)`` at which the planner should take over from the policy.

    ``stall``: the hand is near and has not come closer for a while. ``touch``: it has moved the piece, whose
    positions are ``pieces``. Whichever comes first counts. ``random``: any moment from one second after the policy
    began, at observation ``first``, until then, or until the closest approach if neither happened.
    """
    found, best, improved = None, math.inf, time[first]
    for i in range(first, len(gaps)):
        if np.linalg.norm(pieces[i] - pieces[first]) > MOVED:
            found = i, 'touch'
            break
        if gaps[i] < best - CLOSER:
            best, improved = gaps[i], time[i]
        elif gaps[i] <= NEAR and time[i] - improved >= STALLED_S:
            found = i, 'stall'
            break
    end = found[0] if found else first + int(np.argmin(gaps[first:]))
    moments = [i for i in range(first, end) if time[i] - time[first] >= EARLIEST_S]
    return [*([found] if found else []), *([(int(rng.choice(moments)), 'random')] if moments else [])]


class CoastingRecorder(Recorder):
    """Lets what is under way when the planner takes over die out smoothly on top of the planned motion.

    That is the arm's speed, and how far its targets are ahead of its joints: a policy may be pressing the arm against
    something or into its own joint stop, and letting go of that at once would make the arm spring away.
    """
    speed, ahead, since = None, 0., 0

    def coast(self):
        here = np.asarray(self.world.joints(), float)
        self.speed, self.ahead, self.since = np.asarray(self.world.joint_velocities(), float), self.request - here, len(self.requested)
        self.request = here

    def tick(self):
        elapsed = (len(self.requested) + 1 - self.since) * DT
        if self.speed is None or elapsed >= COAST_S:
            return super().tick()
        planned, left = self.request, 1 - elapsed / COAST_S
        # The first part starts at ``speed`` and the second at ``ahead``, standing still; both end without a jolt.
        self.request = planned + self.speed * elapsed * left ** 3 + self.ahead * left ** 3 * (1 + 3 * elapsed / COAST_S)
        super().tick()
        self.request = planned


class Recovery(Demonstration):
    recorder_type = CoastingRecorder

    def rebuild(self, rollout, observation):
        """Run the policy's own targets up to this observation, which must come out exactly as it was."""
        recorder, tick = self.recorder, round(rollout['time_s'][observation] / DT)
        for phase, request in zip(rollout['tick_phase'][:tick], rollout['requested_joint_targets_rad'][:tick], strict=True):
            recorder.phase, recorder.request = 'settle' if phase == 'settle' else 'policy', np.asarray(request, float)
            recorder.tick()
        if not (np.array_equal(self.world.joints(), rollout['joint_positions_rad'][observation])
                and np.array_equal(self.world.poses(), rollout['body_poses_xyz_wxyz'][observation])
                and np.array_equal(self.world.joint_velocities(), rollout['tick_joint_velocities_rad_s'][tick])):
            raise Refused('the rollout does not reproduce')
        return tick

    def held(self):
        """Whether any piece touches both fingers."""
        links = {}
        for link, body, *_ in self.world.current_arm_contacts():
            if body > 0:
                links.setdefault(int(body), set()).add(int(link))
        return any(set(planner.FINGERS) <= touching for touching in links.values())

    def rehearse(self, above, seconds, route):
        """The highest joint acceleration, in rad/s^2, of this way in, tried in a copy of the world."""
        world = type(self.world).restore(self.world.save())
        trial = copy.copy(self)
        trial.world, trial.plan = world, dict(self.plan, route=route)
        trial.recorder = self.recorder_type(world, self.target, self.command)
        trial.recorder.request = self.recorder.request.copy()
        trial.recorder.coast()
        trial.approach(above, seconds)
        return highest_acceleration(np.asarray(trial.recorder.dq))

    def choose_way(self):
        """Keep the plan's way in if it is smooth, else take the first smooth one.

        The planner knows where the pieces are, but not where the arm meets itself: a hand pressed against its own
        shoulder comes free with a jerk of 100 rad/s^2, while ordinary approaches stay below 6.
        """
        plan, here = self.plan, np.asarray(self.world.joints(), float)
        above, seconds = ((plan['path'][-1], 3.) if self.command == 'view' else (plan['above'], 2.5) if self.command == 'push'
                          else (np.r_[plan['above'], plan['opened']], 2.5))
        others = () if self.command == 'view' else planner.ways_in(self.arm, here, above, self.scene, self.target)
        for route in itertools.chain([plan['route']], others):
            try:
                if self.rehearse(above, seconds, route) <= SMOOTH:
                    plan['route'] = route
                    return
            except Failed:
                continue
        raise Refused('no smooth way to the piece')

    def finish(self):
        """The command's scripted motion from here, judged by the recorder's own checks."""
        self.recorder.coast()
        success, report = self.with_camera(*getattr(self, self.command)())
        return success, report | (self.surroundings() if self.command == 'push' else {})


def highest_acceleration(speeds):
    """In rad/s^2, from joint velocities of every tick, over steps of 20 ms."""
    return float(np.abs(np.diff(speeds[::round(1 / 50 / DT)], axis=0)).max() * 50)


def plan_from_here(arm, scene, command, target, goal, here, rng):
    """A plan for the original command and goal that starts at joints ``here``."""
    if command == 'view':
        plan = planner.plan_view(arm, scene, target, rng, here=here)
        seen = planner.image_position(arm.site(here, 'wrist_cam'), scene.centre(target), plan['fovy'])
        if seen is not None and max(abs(seen[0] - .5), abs(seen[1] - .5)) <= .15 and plan['wrist'].pixels(here, scene.poses, target) >= planner.VIEW_PIXELS:
            raise Refused('already at the goal')
        return plan
    if command == 'grasp':
        return planner.plan_grasp(arm, scene, target, rng, here=here)
    centre, cloud = scene.centre(target), scene.clouds[target]
    if command == 'place':
        if np.linalg.norm(scene.poses[target][:2] - goal) <= WITHIN['place'] and abs(cloud[:, 2].min() - planner.TABLE_Z) <= .001:
            raise Refused('already at the goal')
        return planner.plan_place(arm, scene, target, rng, here=here, only=goal)
    if planner.covered(scene, target):
        raise Refused('something lies on top of the piece')
    if np.linalg.norm(centre[:2] - goal) <= max(WITHIN['push'], .01):
        raise Refused('already at the goal')  # Or too near for the 10 mm that a push must move the piece.
    others = scene.others(target)
    gap = float(cKDTree(others[:, :2]).query(cloud[::3, :2] + goal - centre[:2])[0].min())
    if gap < planner.PUSH_GAP:
        raise Refused('the goal is no longer clear of other pieces')
    stroke = planner.next_stroke(arm, cloud, centre, goal, (here, arm.home))
    if stroke is None:
        raise Refused('push out of reach')
    own = cKDTree(np.vstack([others, cloud]))
    if not arm.camera_clear([*stroke['path'][::5], stroke['path'][-1]], own):
        raise Refused('camera would pass through a piece')
    route = planner.way_in(arm, here, stroke['above'], scene, target)
    if route is None or not arm.clear([stroke['above'], stroke['path'][0]], own, touch=True):
        raise Refused('no clear way to the piece')
    return dict(stroke, goal=goal.tolist(), goal_gap=gap, route=route)


def recover(arm, start, rollout, observation, kind, policy, rng):
    """Finish a rollout from one of its observations. Returns ``(doc, channels, report)`` like ``record``.

    ``start`` is the recording whose first moment and command the rollout used. ``policy`` identifies what drove it,
    such as its weights' checksum and box format.
    """
    engine(start.doc['engine'], start.folder.parents[2] / 'engine')
    command, target, goal = (start.command[name] for name in ('phrase', 'target_index', 'goal_xy'))
    goal = None if goal is None else np.asarray(goal, float)
    scene = planner.Scene(start.pile.part_bytes, np.asarray(rollout['body_poses_xyz_wxyz'][0]), start.static_boxes)
    demo = Recovery(arm, scene, command, target, dict(goal=None if goal is None else goal.tolist()), saved=True)
    tick = demo.rebuild(rollout, observation)
    demo.take_over()
    if demo.camera_overlap() > CAMERA_OVERLAP_MM:
        raise Refused('the camera is inside a piece')
    if demo.held():
        raise Refused('a piece is in the jaws')
    demo.scene = planner.Scene(scene.parts, np.asarray(demo.world.poses(), float), scene.walls)
    try:
        demo.plan = plan_from_here(arm, demo.scene, command, target, goal, np.asarray(demo.world.joints(), float), rng)
    except planner.NoPlan as error:
        raise Refused(str(error)) from error
    demo.choose_way()
    speed = np.asarray(demo.world.joint_velocities(), float)
    try:
        success, report = demo.finish()
    except Failed as error:
        success, report = False, dict(failure=str(error))
    channels = demo.recorder.channels()
    doc = document(arm, start.pile, scene, command, target, None if goal is None else goal.tolist(), channels, success, report, start.doc['engine'], start.doc.get('placement'))
    frames = channels['tick_joint_velocities_rad_s'][tick:tick + round(1 / DT) + 1]
    takeover = dict(kind=kind, tick=tick, after_s=tick * DT, rollout_sha256=channels_sha256(rollout), start_recording_sha256=start.doc['recording_sha256'], policy=policy,
                    speed_rad_s=float(np.abs(speed).max()), first_second_acceleration_rad_s2=highest_acceleration(frames))
    return dict(doc, source=SOURCE, prefix_ticks=tick, prefix_sha256=takeover['rollout_sha256'], takeover=takeover), channels, report
