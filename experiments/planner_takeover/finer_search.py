"""Finer leans and slightly turned jaws, for moments at which none of the usual grasps fits.

``finer()`` is a context in which ``grasp_continuation``'s two searches go on after their usual options with those of ``so101.all_grasps.finer``.
The usual ones stay first, and ``fit``, the way there and the proof in the engine judge every option as before.
"""
from contextlib import contextmanager

from so101 import all_grasps
from so101 import grasp_continuation as grasping


def more(arm, scene, target, toward, seed):
    """The finer options that leave room for the fixed jaw, jaws along the piece's sides before turned ones, nearest first."""
    points, found = all_grasps.Pile(scene).beside(target), []
    for askew in all_grasps.FINE_TURNS:
        options = all_grasps.finer(arm, scene, target, toward, seed, askew)
        if options:
            free = all_grasps.jaw_free(arm.shover or arm, options, points)
            found += sorted((option for option, room in zip(options, free) if room), key=lambda option: option[0])
    return found


@contextmanager
def finer():
    nearest, recorded = grasping.nearest_grasps, grasping.recorded_grasps

    def nearest_then_finer(arm, scene, target, toward, seed):
        return nearest(arm, scene, target, toward, seed) + more(arm, scene, target, toward, recorded(arm, scene, target, toward)[0])

    def recorded_then_finer(arm, scene, target, toward):
        seed, options = recorded(arm, scene, target, toward)
        return seed, options + more(arm, scene, target, toward, seed)
    grasping.nearest_grasps, grasping.recorded_grasps = nearest_then_finer, recorded_then_finer
    try:
        yield
    finally:
        grasping.nearest_grasps, grasping.recorded_grasps = nearest, recorded
