"""Many short policy episodes from saved late moments of recordings.

A ``PreparedStart`` plays a recording once up to a given moment and keeps the engine's state in memory together with
what the recorder had measured by then. A ``Slot`` owns one engine world and starts episodes in it from any prepared
start of the same engine build, which takes milliseconds instead of a replay. Episodes are ``PolicyTrial`` objects,
so they are judged by the same checks.
"""
from collections import Counter, deque
import copy
import pickle

import numpy as np

from so101.policy_trial import PolicyTrial, RecordedPlayer


class AlreadyAchieved(ValueError):
    """At this start the outcome already holds, so an episode from it would teach nothing."""


class NotReproduced(ValueError):
    """In this engine build the recording's own targets no longer succeed from here."""


def _own(value):
    """A copy that an episode may change. What is inside lists is never changed, so it stays shared."""
    return value.copy() if isinstance(value, (list, dict, set, deque, Counter, np.ndarray)) else value


class PreparedStart:
    def __init__(self, arm, trajectory, late, limit_s=None, allow_achieved=False, build=None, lead_limit_deg=None):
        """``late``, ``limit_s`` and ``build`` as for ``PolicyTrial``. With ``allow_achieved`` starts whose outcome already holds are kept, for measuring.

        ``lead_limit_deg``, five numbers, keeps the applied arm targets that close to the measured joints in every
        episode from this start, but not in the recording's own motion before it.

        In another build than the recording's own, its targets must still succeed from here.
        """
        limit = None if lead_limit_deg is None else np.radians(np.asarray(lead_limit_deg, float))
        if limit is not None and (limit.shape != (5,) or not (np.isfinite(limit) & (limit > 0)).all()):
            raise ValueError('lead_limit_deg needs a positive number for each of the five arm joints')
        trial = PolicyTrial(arm, trajectory, limit_s, late, build)
        self.late = trial.outcome()['late_start']
        if self.late['achieved_at_start'] and not allow_achieved:
            raise AlreadyAchieved(f"the outcome already holds at {self.late['time_s']:.2f} s")
        self.state = trial.demo.world.save()
        recorder = trial.demo.recorder
        # Plain arrays take a fraction of the memory of the engine's nested lists.
        recorder.observations = [(time, phase, *(np.asarray(value, float) for value in values)) for time, phase, *values in recorder.observations]
        for name in ('q', 'dq', 'requested', 'applied'):
            setattr(recorder, name, list(np.asarray(getattr(recorder, name), float)))
        recorder.start = np.asarray(recorder.start, float)
        recorder.world = trial.demo.world = None
        self.trial, self.lead_limit = trial, None  # The test below is of the recording as it is.
        self._check(arm, trajectory, late, limit_s, build)
        self.lead_limit = limit

    def _check(self, arm, trajectory, late, limit_s, build):
        if self.trial.own_build:
            return
        if any(self.late['joint_offset']):  # The recording's targets do not fit a shifted start, so test the same start without the shift.
            PreparedStart(arm, trajectory, {name: value for name, value in late.items() if name != 'joint_offset'}, limit_s, True, build)
        elif not self.proven(trajectory):
            raise NotReproduced('the recording does not succeed in this engine build')

    def proven(self, trajectory):
        """Whether the recording's own targets succeed from here."""
        trial, player, going = Slot().begin(self), RecordedPlayer(trajectory), True
        while going:
            player.observe(**trial.observe())
            going = trial.run(player.targets()[:16])
        return trial.success

    def begin(self, world):
        """A fresh episode in ``world``, which takes over the saved state."""
        world.reset(self.state)
        world.configure_impulse_ledger()
        trial = copy.copy(self.trial)
        trial.demo = copy.copy(trial.demo)
        trial.demo.recorder = copy.copy(trial.demo.recorder)
        for thing in (trial, trial.demo.recorder):
            for name, value in vars(thing).items():
                setattr(thing, name, _own(value))
        trial.demo.world = trial.demo.recorder.world = world
        trial.demo.recorder.lead_limit = self.lead_limit
        trial.demo.recorder.spent = 0.  # The physics time limit is for the episode, not for preparing it.
        return trial


class ArmPickler(pickle.Pickler):
    """Leaves out the robot, which every process has already and which cannot be pickled."""

    def __init__(self, file, arm):
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self.arm = arm

    def persistent_id(self, value):
        return 'arm' if value is self.arm else None


class ArmUnpickler(pickle.Unpickler):
    def __init__(self, file, arm):
        super().__init__(file)
        self.arm = arm

    def persistent_load(self, name):
        return self.arm


class Slot:
    """One engine world, used for one episode after another."""

    def __init__(self):
        self.world = None

    def begin(self, start):
        if self.world is None:
            import legophys  # The engine build is chosen by the first recording.

            self.world = legophys.World.restore(start.state)
        return start.begin(self.world)
