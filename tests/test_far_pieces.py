"""Robot places for far pieces: the free ones come to lie in the wanted range."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
far_pieces = pytest.importorskip('far_pieces')


def scene(places):
    clouds = [np.array([[x, y, 0.], [x + .01, y + .01, .01]]) for x, y in places]
    return SimpleNamespace(clouds=clouds, poses=np.zeros((len(places), 7)), centre=lambda i: clouds[i].mean(0))


def test_the_free_pieces_come_into_range(monkeypatch):
    places = np.array([[0., 0.], [.01, 0.], [-.01, 0.], [.08, .0], [.08, .02], [.08, -.02]])  # The last three lie free, at one side.
    monkeypatch.setattr(far_pieces.planner, 'Scene', lambda parts, poses, walls: scene(places))
    monkeypatch.setattr(far_pieces.planner, 'covered', lambda flat, i: int(i < 3))
    monkeypatch.setattr(far_pieces.planner, 'base_is_clear', lambda arm, placed: True)

    def place_scene(parts, poses, walls, about, azimuth, radius, turn):
        c, s = np.cos(turn), np.sin(turn)
        return scene((places - places[about]) @ np.array([[c, s], [-s, c]]) + radius * np.array([np.cos(azimuth), np.sin(azimuth)]))
    monkeypatch.setattr(far_pieces.planner, 'place_scene', place_scene)
    placed, about, placement = far_pieces.best_place(None, None, np.zeros((6, 7)), np.random.default_rng(0))
    far = [np.hypot(*placed.centre(i)[:2]) for i in (3, 4, 5)]
    assert all(far_pieces.WANTED[0] - .005 <= d <= far_pieces.MOST[0] + .005 for d in far)
