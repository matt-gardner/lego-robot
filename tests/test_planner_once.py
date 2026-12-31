"""What the page's planner finds out once for all its tries of one command."""
from types import SimpleNamespace

import numpy as np

from so101.grasp_continuation import Continuation


class World:
    """Counts its steps; ``save`` and ``reset`` as the engine's."""

    steps = 0

    def save(self):
        return self.steps

    def reset(self, state):
        self.steps = state

    def configure_impulse_ledger(self):
        pass


class Freeing(Continuation):
    """Whose way out of the pile is ``height`` millimetres in as many ticks."""

    stepped = 0

    def __init__(self, freed):
        self.recorder = SimpleNamespace(world=World(), requested=[0.], request=np.zeros(6), tick=object())
        self.trial, self.speed, self.stuck = SimpleNamespace(freed=freed), np.ones(6), True

    def let_up(self, meanwhile=False):
        self.stuck = False

    def let_go(self, height):
        for i in range(round(height * 1e3)):
            self.recorder.world.steps += 1
            self.recorder.requested.append(float(i))
            Freeing.stepped += 1
        self.recorder.request = np.full(6, height)
        self.speed = np.zeros(6)


def test_the_hand_is_freed_once_for_each_height():
    freed, Freeing.stepped = {}, 0
    for height in (.01, .02, .01, .01, .02):
        going = Freeing(freed)
        own, world = going.recorder.tick, going.recorder.world
        going.back_up(height)
        plain = Freeing(None)
        before = Freeing.stepped
        plain.back_up(height)
        Freeing.stepped = before
        assert going.recorder.world is world and world.steps == plain.recorder.world.steps == round(height * 1e3)
        assert going.recorder.requested == plain.recorder.requested and np.array_equal(going.recorder.request, plain.recorder.request)
        assert not going.stuck and not going.speed.any() and going.recorder.tick is own
        going.recorder.requested.append(9.)  # What a try does afterwards is its own.
        going.recorder.request += 1
    assert Freeing.stepped == 30
