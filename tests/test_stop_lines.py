"""When a round ends early: the error of grasps, and turns that differ only by their noise."""
from contextlib import nullcontext

import numpy as np
import pytest
import torch

import so101.train_entity_sim as trainer
import so101.trajectory_data as data
from so101.same_state import AHEAD, SteadyTurn
from so101.short_round import became_worse


def scores(error, grasps, spread=None):
    found = dict(action_error=dict(arm_degrees=error, by_command=dict(grasp=dict(arm_degrees=grasps))))
    if spread is not None:
        found['panel steady'] = dict(steady=dict(spread_deg=[0., spread, 0.]))
        found['panel goal'] = dict(separation=[0., 0., 0.])
    return found


def test_each_limit_ends_the_round_on_its_own():
    first = scores(2.84, 2.17, 7.3)
    assert became_worse(first, scores(9., 9., 99.)) is None  # Without limits.
    assert became_worse(first, scores(2.84, 2.31, 10.8), 1., .15, 1.5) is None
    assert 'ordinary windows' in became_worse(first, scores(3.9, 2.17, 7.3), 1., .15, 1.5)
    assert 'grasps' in became_worse(first, scores(2.84, 2.33, 7.3), 1., .15, 1.5)
    assert 'spreads' in became_worse(first, scores(2.84, 2.17, 11.), 1., .15, 1.5)


def test_a_limit_without_its_score_is_an_error():
    with pytest.raises(ValueError):
        became_worse(scores(2., 2.), scores(2., 2.), unsteady=1.5)
    with pytest.raises(ValueError):
        became_worse(dict(action_error=dict(arm_degrees=2.)), scores(2., 2.), grasps=.15)


def test_only_differences_between_draws_of_one_state_count(monkeypatch):
    """Each state turns by its own amount, which is no spread; half its draws turn 10 degrees one way, half the other."""
    seen = []

    def plans(policy, batch, *args, window_seeds, **settings):
        seen.extend(window_seeds)
        chunks = torch.zeros(len(window_seeds), 50, 6)
        for row, seed in enumerate(window_seeds):
            state, draw = seed % 1000003 // 100, seed // 1000003
            chunks[row, :, 4] = float(np.radians(40 * state + (10 if draw % 2 else -10)))
        return chunks

    monkeypatch.setattr(trainer, 'supervised_batch_losses', plans)
    monkeypatch.setattr(trainer, 'isolated_evaluation', lambda *args: nullcontext())
    monkeypatch.setattr(data, 'decode_actions', lambda chunk, last, statistics: chunk)
    monkeypatch.setattr(data, 'decode_joints', lambda rows, limits: rows)
    sample = dict(images=torch.zeros(1, 3, 2, 2, dtype=torch.uint8), history_action=torch.zeros(4, 6))
    panel = SteadyTurn([sample] * 3, [0, 100, 200], [None] * 3, draws=4)
    found = panel.evaluate(None, None, 'cpu', 'blind', (1., 1., .1), dict(action_std=np.ones(6), action_mean=np.zeros(6)), batch=5)
    assert found['steady']['spread_deg'] == pytest.approx([10.] * len(AHEAD), abs=.01) and len(set(seen)) == 12
    with pytest.raises(ValueError):
        SteadyTurn([sample], [0], [None], draws=1)
