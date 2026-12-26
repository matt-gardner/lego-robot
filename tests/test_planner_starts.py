"""How planner_starts.py chooses recordings and moments, without the engine."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('scipy')
sys.path.insert(0, str(Path(__file__).parent.parent / 'scripts'))

import planner_starts as starts
from collect_trajectories import ROBOT
from so101.policy_trial import start_tick


def doc(pile, piece, phrase='place', goal=(.1, .2), **more):
    name = f'traj_{pile}_{piece}_{phrase}_{goal[0] if goal else 0}'
    return dict(trajectory_id=name, pile_id=pile, pile_sha256=pile, robot_sha256=ROBOT[6:70], success=True, sft_exclusion=None, recording_id=name,
                command=dict(phrase=phrase, target_index=piece, goal_xy=goal and list(goal)), correction=dict(decision_tick=2000), **more)


def save(folder, entry):
    place = folder / 'trajectories' / entry['pile_id'] / entry['trajectory_id']
    place.mkdir(parents=True)
    (place / 'trajectory.json').write_text(json.dumps(entry))
    return place


class Recording(dict):
    def __init__(self, phases, phrase='place', decision=2000):
        super().__init__(tick_phase=np.array([name for name, ticks in phases for _ in range(ticks)]))
        self.observation_ticks = np.unique(np.ceil(np.arange(0, len(self['tick_phase']) / 500 * 30) / 30 * 500 - 1e-6).astype(int))
        self.command, self.doc = dict(phrase=phrase), dict(correction=dict(decision_tick=decision))


PLACE = [('settle', 250), ('approach', 1250), ('descend', 1000), ('close', 600), ('lift', 900), ('transport', 2000), ('place', 1000), ('release', 500), ('retract', 1500), ('rest', 500)]
PUSH = [('settle', 250), ('approach', 1000), ('descend', 700), ('push', 900), ('retract', 600), ('approach', 700), ('push', 900), ('retract', 600), ('rest', 500)]


def test_questions_nobody_recorded_come_first():
    asked = {('a', 'place', 1): [[.1, .2]], ('a', 'view', 1): [None]}
    ask = lambda phrase, piece, goal: starts.novelty(asked, 'a', dict(phrase=phrase, target_index=piece, goal_xy=goal))
    assert [ask('place', 2, [.1, .2]), ask('push', 1, [.1, .2]), ask('place', 1, [.13, .2]), ask('place', 1, [.105, .2]), ask('view', 1, None)] == [0, 0, 1, 2, 2]


def test_reserved_piles_and_evaluation_sets_stop_everything(tmp_path, monkeypatch):
    monkeypatch.setattr(starts, 'reserved_piles', lambda data: ({'kept'}, {'kept'}))
    save(tmp_path / 'good', doc('a', 1))
    save(tmp_path / 'good', dict(doc('a', 2), success=False))
    save(tmp_path / 'good', {key: value for key, value in doc('a', 3).items() if key != 'correction'})
    found = starts.candidates(tmp_path, [tmp_path / 'good', tmp_path / 'good'], ['place'], {})
    assert [entry['command']['target_index'] for _, _, entry in found['place']] == [1]
    save(tmp_path / 'bad', doc('kept', 1))
    with pytest.raises(SystemExit, match='not for training'):
        starts.candidates(tmp_path, [tmp_path / 'bad'], ['place'], {})
    save(tmp_path / 'marked', dict(doc('b', 1), correction=dict(decision_tick=1, use='evaluation only')))
    with pytest.raises(SystemExit, match='not for training'):
        starts.candidates(tmp_path, [tmp_path / 'marked'], ['place'], {})


@pytest.mark.parametrize('phases, phrase, touches, last', [(PLACE, 'place', 'close', 6500 + 500), (PUSH, 'push', 'push', 5100)])
def test_moments(phases, phrase, touches, last):
    recording, rng = Recording(phases, phrase), np.random.default_rng(0)
    first = int(np.flatnonzero(recording['tick_phase'] == touches)[0])
    assert starts.choose_moment(recording, rng, True, False) == 267
    early = [starts.choose_moment(recording, rng, False, True) for _ in range(200)]
    late = [starts.choose_moment(recording, rng, False, False) for _ in range(200)]
    assert 517 < min(early) and max(early) < first - 250 and first < min(late) and max(late) < last - 250
    assert min(abs(tick - 2000) for tick in early + late) > 100  # The takeover itself is answered already.
    for tick in early + late:
        assert start_tick(recording, **starts.moment(recording['tick_phase'], tick)) == tick


def test_each_piece_once_and_every_pile_before_any_twice(monkeypatch, tmp_path):
    monkeypatch.setattr(starts, 'start_from', lambda arm, data, folder, entry, new, rng: None if entry['pile_id'] == 'none' else dict(pile=entry['pile_id'], piece=entry['command']['target_index'], new=new))
    rows = [(new, tmp_path, doc(pile, piece)) for pile in ('a', 'b', 'c', 'none') for piece, new in ((1, 0), (2, 0), (2, 0), (3, 1))]
    used = {('a', 1)}
    chosen = [start for start, _ in starts.choose(None, None, rows, 5, used, np.random.default_rng(0))]
    assert len({(row['pile'], row['piece']) for row in chosen}) == 5 and ('a', 1) not in {(row['pile'], row['piece']) for row in chosen}
    assert {row['pile'] for row in chosen[:3]} == {'a', 'b', 'c'} and [row['new'] for row in chosen[:3]] == [0, 0, 0]
    everything = starts.choose(None, None, rows, 99, {('a', 1)}, np.random.default_rng(0))
    assert len(everything) == 8  # Three pieces in each of three piles, one of them used before.


def test_the_data_folder_holds_both_kinds_and_moves_with_the_common_folder(tmp_path):
    common = tmp_path / 'common'
    old, new = save(common / 'data', doc('a', 1)), save(common / 'sets/one', doc('b', 2))
    (common / 'data/piles').mkdir()
    for _ in range(2):  # Again changes nothing.
        place = starts.link(common / 'data', common / 'starts', [(None, new)])
    common.rename(tmp_path / 'elsewhere')
    place = tmp_path / 'elsewhere' / place.relative_to(common)
    for folder in (old, new):
        assert (place / 'trajectories' / folder.parent.name / folder.name / 'trajectory.json').exists()
    assert (place / 'piles').is_dir() and sorted(path.name for path in (place / 'trajectories').iterdir()) == ['a', 'b']


def test_a_hand_low_between_pieces_is_not_shifted():
    recording = Recording(PLACE)
    recording['requested_joint_targets_rad'] = recording['tick_joint_positions_rad'] = np.zeros((len(recording['tick_phase']), 6))
    low = SimpleNamespace(site=lambda joints: np.array([.2, 0., starts.planner.TABLE_Z + .05, 1., 0., 0., 0.]))
    assert starts.put_wrong(low, recording, 1000, np.random.default_rng(0)) is None
    high = SimpleNamespace(site=lambda joints: np.array([.2, 0., starts.planner.TABLE_Z + .2, 1., 0., 0., 0.]))
    assert starts.put_wrong(high, recording, 2000, np.random.default_rng(0)) is None  # On its way down.
