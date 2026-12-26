"""The rules of test_starts.py and prove_starts.py, without the engine: only reserved piles, always marked, always the same list."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip('scipy')
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / 'scripts')]

import planner_starts
import prove_starts
import test_starts as made
from test_planner_starts import PLACE, Recording, doc, save


@pytest.fixture
def reserved(monkeypatch):
    for module in (made, prove_starts):
        monkeypatch.setattr(module, 'reserved_piles', lambda data: ({'kept'}, set()))


def run(module, monkeypatch, *words):
    monkeypatch.setattr(sys, 'argv', ['script', *map(str, words)])
    return module.main()


def test_only_reserved_piles_and_only_a_marked_folder(monkeypatch, tmp_path, reserved, capsys):
    (tmp_path / 'piles.txt').write_text('kept\ntrained\n')
    with pytest.raises(SystemExit, match='trained'):
        run(made, monkeypatch, tmp_path, tmp_path / 'EVALUATION-ONLY-test', tmp_path / 'piles.txt')
    with pytest.raises(SystemExit):
        run(made, monkeypatch, tmp_path, tmp_path / 'test', tmp_path / 'piles.txt')
    assert 'EVALUATION-ONLY' in capsys.readouterr().err and not (tmp_path / 'test').exists()


@pytest.mark.parametrize('pile, words, fine', [('kept', ['--evaluation'], True), ('kept', [], False), ('trained', ['--evaluation'], False), ('trained', [], True)])
def test_proofs_keep_training_and_test_apart(monkeypatch, tmp_path, reserved, pile, words, fine):
    class Pool:
        def __init__(self, *args, **kwargs):
            raise InterruptedError  # It got as far as playing.
    monkeypatch.setattr(prove_starts.multiprocessing, 'get_context', lambda kind: type('Context', (), dict(Pool=Pool)))
    (tmp_path / 'list.json').write_text(json.dumps([dict(trajectory=f'{pile}/traj_1')]))
    with pytest.raises(InterruptedError if fine else SystemExit):
        run(prove_starts, monkeypatch, tmp_path, tmp_path / 'list.json', tmp_path / 'proven.json', *words)


def test_a_test_start_never_becomes_a_training_start(monkeypatch, tmp_path):
    monkeypatch.setattr(planner_starts, 'reserved_piles', lambda data: (set(), set()))  # Even if the pile were free one day.
    save(tmp_path / 'answers', dict(doc('kept', 1, 'grasp', None), correction=dict(decision_tick=267, use=made.USE)))
    with pytest.raises(SystemExit, match='not for training'):
        planner_starts.candidates(tmp_path, [tmp_path / 'answers'], ['grasp'], {})


def test_late_starts_lie_before_the_closing():
    recording = Recording(PLACE, decision=267)
    for seed in range(50):
        tick, closes = made.before_closing(recording, np.random.default_rng(seed))
        assert closes == 2500 and 1.5 <= (closes - tick) * .002 <= 2.5 and tick in recording.observation_ticks
        start = made.start_of(with_pile(recording), tick, 'late')
        assert start['use'] == 'evaluation only' and start['kind'] == 'late' and start['start_s'] == tick * .002


def with_pile(recording):
    recording.pile = type('Pile', (), dict(part_bytes=[0] * 5))
    recording.command = dict(phrase='grasp', target_index=1, goal_xy=None)
    recording.doc.update(pile_id='kept', trajectory_id='traj_1', recording_id='r')
    return recording


def test_the_pick_is_even_and_written_once(monkeypatch, tmp_path):
    rows = [dict(trajectory=f'{pile}/{command}{i}', command=command, kind=kind, test_kind=kind) for pile in 'abcd' for command in ('grasp', 'place') for i, kind in enumerate(['whole'] * 8 + ['late'] * 4)]
    chosen = made.pick(rows, 6, 3)
    assert all(sum(row['trajectory'][0] == pile and row['command'] == command for row in chosen) == most for pile in 'abcd' for command, most in (('grasp', 6), ('place', 3)))
    assert sum(row['kind'] == 'whole' and row['command'] == 'grasp' for row in chosen) == 12
    (tmp_path / 'proven.json').write_text(json.dumps(rows))
    out = tmp_path / 'EVALUATION-ONLY-test'
    out.mkdir()
    words = tmp_path, out, tmp_path / 'none', '--list', tmp_path / 'proven.json'
    run(made, monkeypatch, *words)
    assert len(json.loads((out / 'TEST.json').read_text())) == 4 * 12
    with pytest.raises(FileExistsError):
        run(made, monkeypatch, *words)


def test_the_list_is_fixed():
    rows = [dict(trajectory=str(i)) for i in range(30)]
    first = made.number(rows, 7)
    assert first == made.number(rows, 7) and first != made.number(rows, 8)
    assert sorted(row['trajectory'] for row in first) == sorted(map(str, range(30))) and len({row['name'] for row in first}) == len({row['seed'] for row in first}) == 30
