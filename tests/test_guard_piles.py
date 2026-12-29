"""The guard piles must be found from every data folder, and never silently be none."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'experiments/planner_takeover'))
from guard import guard_piles


def test_guard_piles(tmp_path):
    (tmp_path / 'data').mkdir()
    (tmp_path / 'other-commands/dagger-8/data').mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        guard_piles(tmp_path / 'data')
    (tmp_path / 'other-commands/short-winner').mkdir()
    file = tmp_path / 'other-commands/short-winner/piles.txt'
    file.write_text('')
    with pytest.raises(ValueError):
        guard_piles(tmp_path / 'data')
    file.write_text('pile_0001 pile_0002\n')
    assert guard_piles(tmp_path / 'data') == guard_piles(tmp_path / 'other-commands/dagger-8/data') == {'pile_0001', 'pile_0002'}
