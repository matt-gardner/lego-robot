"""A larger place to put pieces: a circle on the table in which they may end up anywhere, also on each other."""
import numpy as np
from scipy.spatial import cKDTree

SMALLEST, LARGEST = .02, .12  # Metres from the middle to the rim that a person may ask for.
FINGERS = .012  # Metres of free table round a piece that the fingers need to let go of it.
AIM_OFF = .008  # Metres by which a piece may miss the spot aimed at. So far inside the rim lies every spot.
STEP = .005  # Metres between the spots looked at.


def freest_spot(points, others, area, reachable=lambda spot: True):
    """Where in ``area``, a circle ``(x, y, radius)``, a piece with these ``points`` has the most room among the points of ``others``: (x, y), or None if none of it is ``reachable``.

    Of spots with room enough the one nearest the middle is taken. Lying turned in the hand, a piece needs its farthest corner's room on every side.
    """
    x, y, radius = area
    points, others = np.asarray(points, float), np.asarray(others, float).reshape(-1, 3)
    middle = (points[:, :2].min(0) + points[:, :2].max(0)) / 2
    size = np.linalg.norm(points[:, :2] - middle, axis=1).max()
    inner = max(0., radius - AIM_OFF)
    steps = np.arange(-np.floor(inner / STEP), np.floor(inner / STEP) + 1) * STEP
    off = np.stack(np.meshgrid(steps, steps, indexing='ij'), -1).reshape(-1, 2)
    off = off[np.linalg.norm(off, axis=1) <= inner + 1e-9]
    spots = np.array([x, y]) + off
    spots, off = (rows[[bool(reachable(spot)) for spot in spots]] for rows in (spots, off))
    if not len(spots):
        return None
    near = others[np.linalg.norm(others[:, :2] - [x, y], axis=1) < radius + size + FINGERS]
    room = np.minimum(cKDTree(near[:, :2]).query(spots)[0] - size, FINGERS) if len(near) else np.full(len(spots), FINGERS)
    best = np.lexsort((np.linalg.norm(off, axis=1).round(6), -room.round(3)))[0]
    return spots[best].tolist()
