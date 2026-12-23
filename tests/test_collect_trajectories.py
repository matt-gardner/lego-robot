"""Collection counts the same windows that training will use."""
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip('scipy')
sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
import collect_trajectories as collect
import list_push_strokes


def test_attempts_follow_the_requested_mix():
    mix, begun, rng = dict(push=4., place=3., grasp=2., view=1.), collect.Counter(), collect.np.random.default_rng(0)
    for _ in range(20):
        begun[collect.next_command(mix, begun, rng)] += 1
    assert dict(begun) == dict(push=8, place=6, grasp=4, view=2)
    assert collect.share('push=4') == ('push', 4.)
    with pytest.raises(collect.argparse.ArgumentTypeError):
        collect.share('push')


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
