"""crowded.py: touches of neighbours and the order of what goes wrong first."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[1] / 'experiments/planner_takeover'))
import crowded

ARGS = argparse.Namespace(touch=.25, level=4., turn=10., high=4., pushed=3.)
RIGHT, WRONG = dict(level=1., high=1., turn=2., away=2.), dict(level=1., high=1., turn=40., away=2.)


def look(s, hand=RIGHT, aim=RIGHT, pixels=400):
    return dict(s=s, hand=hand, aim=aim, pixels=pixels, held=False, near=True)


def row(looks, close=RIGHT, first_close=1.5, **more):
    return dict(dict(looks=looks, close=close, first_close=first_close, closings=int(first_close is not None), length=3., success=False, lifted=None, pushed=0.), **more)


def line(rows):
    return dict(target=7, outcome=dict(touches=dict(rows=rows)))


def test_only_touches_that_last_count():
    assert crowded.neighbour_touch([[0, []], [100, [[4, 3, 1.]]], [150, []]], 7, 0, 1000, 125) is None
    assert crowded.neighbour_touch([[0, []], [100, [[4, 3, 1.]]], [180, [[5, 3, 1.]]], [260, []]], 7, 0, 1000, 125) == 100  # Changes, but never lets go.
    assert crowded.neighbour_touch([[0, []], [100, [[4, 7, 1.], [5, -1, 1.]]]], 7, 0, 1000, 125) is None  # The told piece and the table.
    assert crowded.neighbour_touch([[0, []], [950, [[4, 3, 1.]]]], 7, 0, 1000, 125) is None  # Closes before it has lasted.


def test_first_in_time_counts():
    looks, touching = [look(0.), look(.5), look(1.)], [[0, []], [400, [[4, 3, 1.]]], [700, []]]
    name = lambda *args: crowded.study(*args, 0, ARGS)[0]
    assert name(row(looks), line(touching)) == 'touch'
    assert crowded.study(row(looks, close=dict(WRONG, high=9.)), line(touching), 0, ARGS)[1]['stands'] == ['turned', 'too high']
    assert crowded.study(row(looks), line(touching), 0, ARGS)[1]['stands'] == ['all right']
    assert name(row([look(0., pixels=9), look(.5, pixels=9), look(1.)]), line(touching)) == 'hidden'  # Seen only after the touch.
    assert name(row(looks, close=WRONG), line([[0, []]])) == 'turn'
    assert name(row(looks, close=None), line([[0, []]])) == 'wrong piece'
    assert name(row(looks), line([[0, []], [800, [[4, 3, 1.], [5, 3, 1.]]]])) == 'wrong piece'
    assert name(row(looks, pushed=9.), line([[0, []]])) == 'pushed away'
    assert name(row(looks, close=dict(RIGHT, high=-6.)), line([[0, []]])) == 'too low'
    assert name(row(looks), line([[0, []]])) == 'right, not lifted'
    assert name(row(looks, first_close=None, close=None), line([[0, []]])) == 'stood right, no closing'
    assert name(row(looks, lifted=2.), line(touching)) == 'lost after lift'
    assert name(row(looks, success=True), line(touching)) is None
