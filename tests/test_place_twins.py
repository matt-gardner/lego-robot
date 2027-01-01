"""How continue_commands.py --empty makes its pairs, with a stand-in for the engine."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('scipy')
sys.path.insert(0, str(Path(__file__).parent.parent / 'scripts'))

import continue_commands as driver
from so101.demo_recorder import DT
from so101.policy_trial import start_tick

PHASES = [('settle', 250), ('approach', 1250), ('descend', 1050), ('close', 650), ('lift', 900), ('transport', 3000), ('place', 1200), ('release', 500), ('retract', 1500), ('rest', 500)]
CLOSES, TRANSPORT = 2550, 4100


class Recording(dict):
    def __init__(self):
        phases = np.array([name for name, ticks in PHASES for _ in range(ticks)])
        targets = np.zeros((len(phases), 6))
        targets[:, 0] = np.linspace(0., 1., len(phases))
        targets[:, 5] = np.interp(np.arange(len(phases)), [0, CLOSES, CLOSES + 500], [.1, .1, -.17])
        super().__init__(tick_phase=phases, requested_joint_targets_rad=targets)
        self.observation_ticks = np.unique(np.ceil(np.arange(0, len(phases) / 500 * 30) / 30 * 500 - 1e-6).astype(int))
        self.command, self.doc = dict(phrase='place', target_index=0), dict(pile_id='pile_1')


@pytest.fixture
def engine(monkeypatch):
    """Trials that remember what they were told. ``caught`` says after how many misses the piece is really missed."""
    made = []
    state = SimpleNamespace(caught=0, made=made)

    class Trial:
        def __init__(self, arm, recording, limit_s, late, build):
            self.late, self.told = late, []
            self.begin = start_tick(recording, late['phase'], late['offset_s'], late['occurrence'])
            self.demo = SimpleNamespace(recorder=self)
            made.append(self)

        def _tick(self, request):
            self.told.append(np.asarray(request))

        def _lifted(self):
            return 0.

    def press(trial):
        empty = [one for one in made if one.told]
        return not trial.told or len(empty) <= state.caught
    monkeypatch.setattr(driver, 'PolicyTrial', Trial)
    monkeypatch.setattr(driver, 'both_jaws_press', press)
    monkeypatch.setattr(driver, 'grips', press)
    monkeypatch.setattr(driver, 'move_hand', lambda arm, joints, shift: np.asarray(joints[:5]) + [*shift, 0., 0.])
    return state


ARM = SimpleNamespace(world=SimpleNamespace(arm_limits=lambda: [(-3., 3.)] * 6))


@pytest.mark.parametrize('number', range(1, 40))
def test_both_hands_stand_at_the_same_moment(engine, number):
    recording = Recording()
    how, tick, empty, holding, late, shift = driver.go_empty(ARM, recording, number, np.random.default_rng(number))
    targets = recording['requested_joint_targets_rad']
    assert how == ('missed' if number % 4 else 'dropped')
    assert holding.begin == tick == empty.begin + len(empty.told) and tick in recording.observation_ticks and not holding.told
    assert CLOSES + 550 <= tick < TRANSPORT + 750 + 250  # The jaws are shut, and the piece is still far from its goal.
    told = np.array(empty.told)
    if how == 'missed':
        assert empty.begin <= CLOSES and 4. <= shift <= 21. and np.allclose(told[:, :3] - targets[empty.begin:tick, :3], late['joint_offset'][:3])
        assert np.array_equal(told[:, 5], targets[empty.begin:tick, 5])
    else:
        opened = np.flatnonzero(told[:, 5] > targets[empty.begin:tick, 5] + 1e-9)
        assert np.array_equal(told[:, :5], targets[empty.begin:tick, :5]) and shift == 0. and 'joint_offset' not in late
        assert (told[:, 5] - targets[empty.begin:tick, 5]).max() == pytest.approx(driver.DROP_RAD, abs=1e-3)
        assert (len(told) - 1 - opened[-1]) * DT >= driver.UNSEEN_S - .01  # Nothing of it is left in what a policy sees of the past.


def test_a_piece_that_was_caught_is_missed_by_more(engine):
    engine.caught = 2
    _, _, empty, _, late, shift = driver.go_empty(ARM, Recording(), 1, np.random.default_rng(0))
    assert sum(bool(one.told) for one in engine.made) == 3 and shift >= 10.
    engine.made.clear()
    engine.caught = 99
    with pytest.raises(ValueError, match='stays in the hand'):
        driver.go_empty(ARM, Recording(), 1, np.random.default_rng(0))


@pytest.mark.parametrize('options', [['--empty'], ['--empty', '--own-only'], ['--beside-goal'], ['--now', 'release', '--beside-goal', '--own-only', '--from-commands', 'place', '--commands', 'place'],
                                     ['--empty', '--own-only', '--hanging', '--from-commands', 'place', '--commands', 'place']])
def test_options_that_do_not_go_together(monkeypatch, tmp_path, options, capsys):
    monkeypatch.setattr(sys, 'argv', ['continue_commands.py', str(tmp_path), str(tmp_path / 'out'), *options])
    with pytest.raises(SystemExit):
        driver.main()
    assert '--empty' in capsys.readouterr().err or '--beside-goal' in options
