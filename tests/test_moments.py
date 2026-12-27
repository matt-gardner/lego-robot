"""``so101.moments`` without the engine: every kept state goes on from its own tick, and the running episode is not changed."""
from collections import Counter
from types import SimpleNamespace

from so101.episodes import PreparedStart
from so101.moments import Moments, load, ticks


class World:
    """Counts its steps; ``save`` and ``reset`` as the engine's."""

    def __init__(self):
        self.steps = 0

    def save(self):
        return dict(steps=self.steps)

    def reset(self, state):
        self.steps = state['steps']

    def configure_impulse_ledger(self):
        pass


class Holder:
    pass


def running():
    arm, trial = SimpleNamespace(name='arm'), Holder()
    trial.arm, trial.demo, trial.seen = arm, Holder(), Counter()
    trial.demo.recorder = Holder()
    trial.demo.world = trial.demo.recorder.world = World()
    trial.demo.recorder.requested, trial.demo.recorder._measure = [], lambda: None  # As ``Touches`` leaves it: cannot be pickled.
    return arm, trial


def step(trial, count):
    for _ in range(count):
        trial.demo.world.steps += 1
        trial.demo.recorder.requested.append(trial.demo.world.steps)
        trial.seen['steps'] += 1


def test_each_moment_goes_on_from_its_own_tick(tmp_path):
    arm, trial = running()
    start = SimpleNamespace(late=dict(tick=0, phase='approach'), lead_limit=None)
    moments = Moments(arm, start)
    for _ in range(4):
        step(trial, 250)
        moments.keep(trial)
    assert moments.error is None and trial.demo.recorder.world is trial.demo.world and '_measure' in vars(trial.demo.recorder)
    path = tmp_path / 'e1.states'
    moments.write(path)
    assert ticks(path) == [250, 500, 750, 1000] and [p.name for p in tmp_path.iterdir()] == ['e1.states']
    for tick in (750, 250):
        found, world = load(path, arm, tick), World()
        assert isinstance(found, PreparedStart) and found.late == dict(tick=tick, phase='approach') and found.trial.arm is arm
        again = found.begin(world)
        assert world.steps == tick == len(again.demo.recorder.requested) == again.seen['steps']
        step(again, 10)
        assert len(found.trial.demo.recorder.requested) == tick  # A second try from the same state begins alike.
    assert len(trial.demo.recorder.requested) == 1000 and start.late['tick'] == 0


def test_an_error_ends_the_notes_and_not_the_episode(tmp_path):
    arm, trial = running()
    moments = Moments(arm, SimpleNamespace(late={}, lead_limit=None))
    moments.keep(trial)
    trial.demo.world.save = None
    step(trial, 10)
    moments.keep(trial)
    moments.keep(trial)
    assert moments.error.startswith('TypeError') and len(moments.kept) == 1
