"""Collection counts the same windows that training will use."""
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip('scipy')
sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
import collect_trajectories as collect
import list_push_strokes
import replace_pushes


def test_attempts_follow_the_requested_mix():
    mix, begun, rng = dict(push=4., place=3., grasp=2., view=1.), collect.Counter(), collect.np.random.default_rng(0)
    for _ in range(20):
        begun[collect.next_command(mix, begun, rng)] += 1
    assert dict(begun) == dict(push=8, place=6, grasp=4, view=2)
    assert collect.share('push=4') == ('push', 4.)
    with pytest.raises(collect.argparse.ArgumentTypeError):
        collect.share('push')


def test_replacements_keep_the_piece_first_then_take_another_and_resume_from_the_log(monkeypatch, tmp_path):
    from types import SimpleNamespace

    text = '# note\npile_0001/traj_a 2 9 training 1/1\npile_0002/traj_b 0 9 not-in-view 1/2\n'
    assert replace_pushes.wanted(text, 'training') == [('pile_0001/traj_a', 2)]
    done, tried = replace_pushes.progress([dict(replaces='x', success=False), dict(replaces='x', success=True), dict(replaces='y')])
    assert done == {'x'} and tried == dict(x=2, y=1)
    monkeypatch.setattr(replace_pushes, 'load_pile', lambda path: SimpleNamespace(poses=[None] * 4))
    monkeypatch.setattr(collect, 'guarded', lambda data, out, pile, command, cell, used, seed: dict(pile=pile, used=used, cell=cell, seed=seed))
    first, again, other = (replace_pushes.one(tmp_path, 'pile_0001/traj_a', 2, attempt, 4) for attempt in (0, 0, 4))
    assert first['used'] == {0, 1, 3} and first['same_piece'] and (first['cell'], first['seed']) == (again['cell'], again['seed'])
    assert other['used'] == {2} and not other['same_piece'] and other['replaces'] == 'pile_0001/traj_a'


@pytest.mark.parametrize('free, expected', ((3, 3), (None, 5)))
def test_a_push_takes_another_piece_when_the_way_is_blocked(monkeypatch, tmp_path, free, expected):
    from types import SimpleNamespace

    scene = SimpleNamespace(centre=lambda target: collect.np.zeros(3))
    pile = SimpleNamespace(static_boxes=[], part_bytes=(), poses=[None] * 9, part_ids=list('abcdefghi'))
    pushed = []

    def record(arm, pile, scene, command, target, plan, placement, timing):
        pushed.append((target, plan['made_for']))
        return dict(success=False), dict(time_s=[], joint_positions_rad=collect.np.zeros((1, 6))), {}

    for name, value in dict(load_arm=lambda path: None, load_pile=lambda path: pile, record=record).items():
        monkeypatch.setattr(collect, name, value)
    for name, value in dict(Scene=lambda *_: SimpleNamespace(clouds=[]), target_order=lambda *_: range(9), covered=lambda scene, i: 0, place_scene=lambda *_: scene,
                            base_is_clear=lambda *_: True).items():
        monkeypatch.setattr(collect.planner, name, value)
    monkeypatch.setitem(collect.planner.PLANNERS, 'push', lambda arm, scene, target, rng: dict(goal=[.2 - .03 * target, 0.], goal_gap=.05, blocked=target != free, made_for=target))
    row = collect.attempt(tmp_path, tmp_path, 'pile', 'push', [0, 0], set(), 1)
    assert pushed == [(expected, expected)] and row['blocked'] == (free is None)


def test_push_strokes_and_the_return_home_are_split_by_phase():
    stroke = ['approach'] * 5 + ['descend'] * 3 + ['push'] * 4
    phase = ['settle'] * 2 + stroke + ['retract'] * 6 + stroke + ['retract'] * 16 + ['rest'] * 5
    assert list_push_strokes.stroke_ranges(phase, 10) == ([(2, 20), (20, 38)], 38)


def test_failed_attempts_are_counted_per_pile_and_command(tmp_path):
    log = tmp_path / 'attempts.jsonl'
    assert not collect.failures(log)
    rows = [('a', 'grasp', False), ('a', 'grasp', True), ('a', 'place', None), ('b', 'grasp', False), ('b', 'grasp', False)]
    log.write_text(''.join(json.dumps(dict(pile=pile, command=command, success=success)) + '\n' for pile, command, success in rows))
    assert collect.failures(log) == {('a', 'grasp'): 1, ('a', 'place'): 1, ('b', 'grasp'): 2}


def test_windows_do_not_overlap_and_need_history_and_horizon(monkeypatch):
    monkeypatch.setattr(collect, 'continuous_ranges', lambda trajectory: [(0, 60), (100, 260)])
    monkeypatch.setattr(collect, 'policy_rows', lambda trajectory, low, high: [dict(prior_valid=i > 0) for i in range(low, high)])
    assert collect.training_windows(None) == 1 + 3
