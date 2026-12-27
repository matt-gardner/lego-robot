"""``so101.touches`` without the engine: what it notes, and that it neither changes the recorder nor can end an episode."""
import copy
from types import SimpleNamespace

from so101.touches import EVERY, MOST, Touches


class Recorder:
    def __init__(self, contacts):
        self.requested, self.measured, self.asked = [], 0, 0
        recorder = self

        class World:
            def current_arm_contacts(self):
                recorder.asked += 1
                return contacts(len(recorder.requested))

        self.world = World()

    def _measure(self):
        self.measured += 1

    def tick(self):
        self.requested.append(None)
        self._measure()


def run(contacts, ticks):
    recorder = Recorder(contacts)
    touches = Touches(recorder)
    for _ in range(ticks):
        recorder.tick()
    return recorder, touches.told()


def test_changes_only_with_the_deepest_overlap_and_pieces_counted_from_zero():
    def contacts(tick):
        return [] if tick < 20 else [(4, 3, -2e-6), (4, 3, -5e-6), (5, 0, -1e-6)] if tick < 40 else [(4, 3, -9e-6), (5, 0, -1e-6)] if tick < 60 else [(5, 0, -1e-6)]
    recorder, told = run(contacts, 80)
    assert told['rows'] == [[EVERY, []], [20, [[4, 2, 5.], [5, -1, 1.]]], [60, [[5, -1, 1.]]]] and not told['cut'] and told['error'] is None
    assert recorder.measured == 80 and recorder.asked == 80 // EVERY


def test_an_error_ends_the_notes_and_not_the_episode():
    def contacts(tick):
        if tick >= 10:
            raise RuntimeError('no')
        return []
    recorder, told = run(contacts, 30)
    assert recorder.measured == 30 and recorder.asked == 2 and told['error'] == 'RuntimeError: no' and len(told['rows']) == 1


def test_the_number_of_changes_is_limited():
    _, told = run(lambda tick: [(4, tick // EVERY % 2, -1e-6)], (MOST + 7) * EVERY)
    assert len(told['rows']) == MOST and told['cut'] == 7


def test_the_prepared_start_keeps_its_own_method():
    prepared = Recorder(lambda tick: [])
    episode = copy.copy(prepared)
    Touches(episode)
    assert '_measure' in vars(episode) and '_measure' not in vars(prepared) and '_measure' not in vars(copy.copy(prepared))
