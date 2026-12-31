"""Whatever ``finger_room`` refuses, ``fit`` refuses too, and ``contact`` finds the same angle from where it is told to begin."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from so101 import arm_planner as planner
from so101 import finger_room


class Hand(planner.Arm):
    """Two fingers without an arm: boxes 12 mm thick, the second farther away the wider the jaw is open."""

    def __init__(self):
        self.opened, self.home = 1.2, np.zeros(6)
        half = np.array([.006, .008, .025])
        self.shapes = [(link, 'box', np.zeros(3), np.eye(3), [half, half], float(np.linalg.norm(half)) + .01) for link in planner.FINGERS]
        self.hands, self.known, self.touch = Jaws(), {}, planner.TOUCH


class Jaws(dict):
    def __contains__(self, jaw):
        return True

    def __missing__(self, jaw):
        up = np.array([0., 0., .02])
        return {planner.FINGERS[0]: (up + [-.008, 0, 0], np.eye(3)), planner.FINGERS[1]: (up + [.008 + .03 * (jaw - planner.CLOSED), 0, 0], np.eye(3))}


def test_what_is_refused_hits_and_contact_starts_no_later_than_it_should():
    arm, rng, refused, met = Hand(), np.random.default_rng(4), 0, 0
    for _ in range(40):
        own = rng.uniform([.001, -.008, -.01], [.02, .008, .01], (60, 3))
        others = rng.uniform(-.04, .04, (12, 3)) + [.0, 0, .02]
        turns = [planner.rotation(q / np.linalg.norm(q)) for q in rng.normal([1, 0, 0, 0], .1, (20, 4))]
        options = finger_room.numbered([(0., rng.uniform(-.004, .004, 3), turn, turn, 0., 0.) for turn in turns])
        free, first = finger_room.room(arm, options, own, others, steps=(1,))
        for option, fits, begin in zip(options, free, first):
            site, turn = option[1], option[2]
            meets = arm.contact(site, turn, cKDTree(own))
            if fits:
                assert arm.contact(site, turn, cKDTree(own), begin) == meets
                met += meets is not None and begin > 0
            elif meets is not None:
                refused += 1
                assert arm.hand_hits(site - turn[:, 2] * planner.TOUCH, turn, float(meets), cKDTree(others))
    assert refused > 20 and met > 20


def test_options_are_asked_in_blocks_and_only_as_far_as_one_looks(monkeypatch):
    asked = []

    def room(arm, options, own, points):
        asked.append(len(options))
        return np.arange(len(options)) % 2 == 0, np.full(len(options), 3)
    monkeypatch.setattr(finger_room, 'room', room)
    monkeypatch.setattr(finger_room, 'fingers_of', lambda arm: SimpleNamespace(reach=.1))
    options = finger_room.numbered([(0., np.zeros(3))] * 150)
    roomy = finger_room.Roomy(None, options, np.zeros((1, 3)), np.zeros((1, 3)))
    assert [roomy(k) for k in range(finger_room.FIRST)] == [(True, 0)] * finger_room.FIRST and not asked
    assert roomy(20) == (True, 3) and roomy(21) == (False, 3) and asked == [64]
    assert roomy(149) == (False, 3) and asked == [64, 22]
