"""Attempts made up of a few straight motions, reviewed as those of the play page are."""
import numpy as np

from so101.play.review import LESSONS, closings, holds, review

FLAT = [1., 0., 0., 0.]
NAMES = ['Brick', 'Box']


def attempt(*parts, piece=(.2, 0., .01), box=(.3, .1, .01), rides=()):
    """``parts``: ``(seconds, hand position, jaw in degrees)``, each reached in a straight line. ``rides``: ``(piece, from, to)`` in seconds, in which it moves with the hand."""
    site, jaw, at, angle = [], [], np.array([.3, 0., .2]), 20.
    for seconds, end, shut in parts:
        for k in range(1, round(seconds * 30) + 1):
            share = k / round(seconds * 30)
            site.append(at + (np.array(end) - at) * share)
            jaw.append(angle + (shut - angle) * min(1., 3 * share))
        at, angle = np.array(end, float), shut
    site, jaw = np.array(site), np.array(jaw)
    bodies = np.tile(np.array([[*piece, *FLAT], [*box, *FLAT]], float), (len(site), 1, 1))
    for which, begin, end in rides:
        a, b = round(begin * 30), min(len(site), round(end * 30))
        bodies[a:b, which, :3] += site[a:b] - site[a]
        bodies[b:, which, :3] = bodies[b - 1, which, :3]
    return np.c_[site, np.tile(FLAT, (len(site), 1))], np.radians(jaw), bodies


def kinds(found):
    return [fault['kind'] for fault in found['faults']]


def test_a_place_after_a_miss_that_is_not_let_go():
    way = attempt((1, (.2, 0, .03), 10), (1, (.2, 0, .03), -9), (1, (.2, 0, .012), 12), (1, (.2, 0, .012), 0), (1, (.2, 0, .08), 0), (2, (.2, -.1, .08), 0), (1, (.2, -.1, .012), 0), (4, (.2, -.1, .012), 0), rides=[(0, 4, 99)])
    found = review(*way, 'place', 0, [.2, -.1], False, NAMES)
    assert kinds(found) == ['closes too high', 'does not let go'] and found['faults'][0]['note'] == '0 mm beside, 20 mm above'
    assert (found['arrived_s'], found['down_s']) == (.8, 7.8) or abs(found['down_s'] - 7.8) < .3
    assert abs(found['first_hold_s'] - 4) < .3 and found['goal_mm'] == 0


def test_a_good_place_has_no_fault():
    way = attempt((1, (.2, 0, .012), 12), (1, (.2, 0, .012), 0), (1, (.2, 0, .08), 0), (2, (.2, -.1, .08), 0), (1, (.2, -.1, .012), 0), (.5, (.2, -.1, .012), 15), (1, (.2, -.1, .1), 15), rides=[(0, 2, 6.1)])
    found = review(*way, 'place', 0, [.2, -.1], True, NAMES)
    assert found['faults'] == [] and found['empty_closings'] == [] and abs(found['at_goal_s'] - 4.8) < .4


def test_the_wrong_piece_in_the_jaws_is_named():
    way = attempt((1, (.3, .1, .012), 12), (1, (.3, .1, .012), -7), (1, (.3, .1, .06), -7), (2, (.2, .02, .06), -7), (1, (.2, .02, .06), 15), rides=[(1, 2, 5.1)])
    found = review(*way, 'grasp', 0, None, False, NAMES)
    assert kinds(found) == ['takes another piece'] and found['other_pieces_held'][0]['piece'] == 'Box'


def test_a_hand_that_never_comes_and_one_that_stands():
    assert kinds(review(*attempt((3, (.3, .1, .1), 20)), 'grasp', 0, None, False, NAMES)) == ['never comes to the piece']
    assert kinds(review(*attempt((1, (.2, 0, .04), 10), (6, (.2, 0, .04), 10)), 'grasp', 0, None, False, NAMES)) == ['stands still at the piece']
    assert all(LESSONS.values())


def test_narrowing_the_jaws_on_the_way_is_no_closing():
    site, jaw, bodies = attempt((2, (.2, 0, .03), 5))
    millimetres = [1e3] * 3 + [1.] * 4
    assert closings(np.degrees(jaw), holds(site * millimetres, bodies * millimetres, np.degrees(jaw))) == []
