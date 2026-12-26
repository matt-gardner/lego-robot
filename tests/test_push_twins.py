"""How continue_commands.py --missed and --after-stroke make their states, with a stand-in for the engine."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('scipy')
sys.path.insert(0, str(Path(__file__).parent.parent / 'scripts'))

import continue_commands as driver
from so101.policy_trial import start_tick

PHASES = [('settle', 250), ('approach', 1000), ('descend', 700), ('push', 1500), ('retract', 600), ('rest', 500)]
BEGIN, END = 1950, 3450  # Of the stroke, which leads 60 mm along x.


class Recording(dict):
    def __init__(self):
        phases = np.array([name for name, ticks in PHASES for _ in range(ticks)])
        ticks = np.unique(np.ceil(np.arange(0, len(phases) / 500 * 30) / 30 * 500 - 1e-6).astype(int))
        self.observation_ticks = ticks[ticks < len(phases)]
        hand = np.interp(np.arange(len(phases)), [0, BEGIN, END], [.10, .10, .16])
        targets = np.zeros((len(phases), 6))
        targets[:, 0] = hand
        bodies = np.zeros((len(self.observation_ticks), 1, 7))
        bodies[:, 0, 0] = np.maximum(.115, hand[self.observation_ticks] + .01)
        bodies[:, 0, 3] = 1.
        super().__init__(tick_phase=phases, requested_joint_targets_rad=targets, body_poses_xyz_wxyz=bodies)
        self.command, self.doc = dict(phrase='push', target_index=0, goal_xy=[.17, 0.]), dict(pile_id='pile_1')
        self.pile = SimpleNamespace(part_bytes=[None])


@pytest.fixture
def engine(monkeypatch):
    state = SimpleNamespace(touch=0, made=[])

    class Trial:
        def __init__(self, arm, recording, limit_s, late, build):
            self.late, self.told, self.first = late, [], np.zeros(3)
            self.begin = start_tick(recording, late['phase'], late['offset_s'], late['occurrence'])
            order = recording['requested_joint_targets_rad'][self.begin - 1] + np.asarray(late.get('joint_offset', np.zeros(6)))
            self.demo = SimpleNamespace(centre=lambda: np.zeros(3), recorder=SimpleNamespace(q=[order], touched_target=0))
            state.made.append(self)

        def _tick(self, request):
            self.told.append(np.asarray(request))
            self.demo.recorder.q.append(np.asarray(request))
            self.demo.recorder.touched_target = int(sum(bool(one.told) for one in state.made) <= state.touch)

    monkeypatch.setattr(driver, 'PolicyTrial', Trial)
    monkeypatch.setattr(driver, 'move_hand', lambda arm, joints, shift: np.asarray(joints[:5]) + [*shift, 0., 0.])
    square = np.array([[x, y, 0.] for x in (-.008, .008) for y in (-.006, .010)])
    monkeypatch.setattr(driver.planner, 'surface_points', lambda part: square)
    return state


ARM = SimpleNamespace(site=lambda q: np.r_[np.asarray(q, float)[:3], 1., 0., 0., 0.], world=SimpleNamespace(arm_limits=lambda: [(-3., 3.)] * 6))


@pytest.mark.parametrize('number', range(27))
def test_the_hand_misses_as_asked_and_at_the_same_moment(engine, number):
    recording = Recording()
    miss, tick, missing, moving, late = driver.miss_piece(ARM, recording, number, np.random.default_rng(number))
    assert miss['how'] == driver.MISSED[number % 9]
    assert moving.begin == tick == missing.begin + len(missing.told) and not moving.told and BEGIN + 150 < tick < END
    piece = recording['body_poses_xyz_wxyz'][:, 0, 0]
    now = piece[np.searchsorted(recording.observation_ticks, tick)]
    assert (now - piece[0]) * 1e3 > 8 - 1e-6 and (.17 - now) * 1e3 > 10 - 1e-6  # The piece has moved, and it still has to go.
    if miss['how'] == 'too high':
        assert 4 <= miss['up_mm'] <= 12.1 and miss['aside_mm'] == 0 and abs(miss['short_mm']) < .2
    elif miss['how'] == 'beside':
        assert 6 + 12 + 3 - .1 <= miss['aside_mm'] <= 6 + 12 + 12.1 and miss['up_mm'] == 0  # Past the nearer edge, which is 6 mm away.
    else:
        assert np.ptp(np.array(missing.told), axis=0).max() == 0 and miss['short_mm'] >= 4  # It stands behind the piece.


def test_a_touch_is_no_miss(engine):
    engine.touch = 1
    driver.miss_piece(ARM, Recording(), 0, np.random.default_rng(0))
    assert sum(bool(one.told) for one in engine.made) == 2
    engine.made.clear()
    engine.touch = 99
    with pytest.raises(ValueError, match='touches the piece'):
        driver.miss_piece(ARM, Recording(), 0, np.random.default_rng(0))


def test_goals_ahead_lie_on_in_the_way_of_the_stroke():
    recording, rng, far = Recording(), np.random.default_rng(1), []
    centre = np.array([.17, 0., 0.])
    scene = SimpleNamespace(centre=lambda i: centre, clouds=[np.array([[.16, 0., 0.], [.18, 0., 0.]] * 3)], others=lambda i: np.array([[.0, .5, 0.]]), walls=[])
    for _ in range(60):
        for goal in driver.goals_ahead(recording, scene, 0, END + 20, rng):
            away = np.subtract(goal, centre[:2])
            assert abs(math.atan2(away[1], away[0])) <= driver.TURNED + 1e-6
            far.append(np.linalg.norm(away) * 1e3)
    far = np.array(far)
    assert ((far >= 30) & (far <= 40) | (far >= 13) & (far <= 20)).all() and .55 < (far >= 30).mean() < .95


@pytest.mark.parametrize('options', [['--missed'], ['--after-stroke', '--own-only', '--from-commands', 'push', '--commands', 'push'], ['--missed', '--after-stroke', '--from-commands', 'push', '--commands', 'push'],
                                     ['--missed', '--own-only', '--from-commands', 'place', '--commands', 'push']])
def test_options_that_do_not_go_together(monkeypatch, tmp_path, options, capsys):
    monkeypatch.setattr(sys, 'argv', ['continue_commands.py', str(tmp_path), str(tmp_path / 'out'), *options])
    with pytest.raises(SystemExit):
        driver.main()
    assert '--missed' in capsys.readouterr().err
