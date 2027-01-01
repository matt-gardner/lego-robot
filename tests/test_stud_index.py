"""The list of unpiled states by visible studs: every pile's best state comes before any pile's second best."""
from pathlib import Path
import sys

import pytest

sys.path[:0] = [str(Path(__file__).parents[1] / folder) for folder in ('scripts', 'experiments/planner_takeover')]
index = pytest.importorskip('stud_index')


def test_different_piles_come_first():
    row = lambda pile, number, studs, tubes: dict(file=f'{pile}-r{number}', pile=pile, round=number, studs=[0] * studs, tubes=[0] * tubes)
    rows = [row('a', 1, 0, 1), row('a', 2, 2, 1), row('b', 1, 0, 0), row('b', 2, 1, 0), row('c', 1, 1, 1)]
    assert [r['file'] for r in index.ranked(rows)] == ['a-r2', 'c-r1', 'b-r2', 'a-r1', 'b-r1']
