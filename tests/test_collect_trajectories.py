"""Collection counts the same windows that training will use."""
from pathlib import Path
import sys

import pytest

pytest.importorskip('scipy')
sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
import collect_trajectories as collect


def test_windows_do_not_overlap_and_need_history_and_horizon(monkeypatch):
    monkeypatch.setattr(collect, 'continuous_ranges', lambda trajectory: [(0, 60), (100, 260)])
    monkeypatch.setattr(collect, 'policy_rows', lambda trajectory, low, high: [dict(prior_valid=i > 0) for i in range(low, high)])
    assert collect.training_windows(None) == 1 + 3
