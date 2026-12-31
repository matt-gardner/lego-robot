"""``so101.moments`` without the engine: every kept state goes on from its own tick, and the running episode is not changed."""
from collections import Counter
import io
import json
from types import SimpleNamespace
import zlib

from so101.episodes import ArmPickler, PreparedStart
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


def test_states_are_kept_apart_and_share_what_is_common(tmp_path):
    arm, trial = running()
    trial.demo.scene, trial.demo.recorder.observations = dict(shapes='x' * 1000), []
    moments = Moments(arm, SimpleNamespace(late=dict(tick=0), lead_limit=None), every=1000)
    for _ in range(9):
        moments.keep(trial)
        step(trial, 250)
        trial.demo.recorder.observations.append((trial.demo.world.steps, 'move', [1., 2.]))
    path = tmp_path / 'e1.states'
    moments.write(path)
    assert ticks(path) == [0, 1000, 2000]
    found = load(path, arm, 1000).trial.demo
    assert found.scene == trial.demo.scene and [row[0] for row in found.recorder.observations] == [250, 500, 750, 1000]
    assert found.recorder.requested == list(range(1, 1001)) and load(path, arm, 0).trial.demo.recorder.requested == []


def test_files_with_complete_states_can_be_read(tmp_path):
    arm, trial = running()
    step(trial, 5)
    made = object.__new__(PreparedStart)
    made.late, made.trial, trial.demo.world, trial.demo.recorder.world = dict(tick=5), trial, None, None
    del trial.demo.recorder._measure
    file = io.BytesIO()
    ArmPickler(file, arm).dump(made)
    packed = zlib.compress(file.getvalue())
    (tmp_path / 'old.states').write_bytes(json.dumps(dict(ticks=[5], bytes=[len(packed)], error=None)).encode() + b'\n' + packed)
    assert load(tmp_path / 'old.states', arm, 5).trial.demo.recorder.requested == [1, 2, 3, 4, 5]


def test_an_error_ends_the_notes_and_not_the_episode(tmp_path):
    arm, trial = running()
    moments = Moments(arm, SimpleNamespace(late={}, lead_limit=None))
    moments.keep(trial)
    trial.demo.world.save = None
    step(trial, 10)
    moments.keep(trial)
    moments.keep(trial)
    assert moments.error.startswith('TypeError') and len(moments.kept) == 1
