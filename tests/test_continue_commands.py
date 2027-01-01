"""The bookkeeping of continue_commands.py, and command_continuation_checks.py in a process of its own because of the engine."""
from collections import Counter
import itertools
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('scipy')

FOLDER = Path(__file__).parent
sys.path[:0] = [str(FOLDER), str(FOLDER.parent / 'scripts')]

import continue_commands as driver
from recorder_checks import BRICK, FLAT, REST
from so101 import arm_planner as planner
from so101.policy_trial import start_tick


def test_checks_pass_in_their_own_process():
    environment = {name: value for name, value in os.environ.items() if not name.startswith(('LEGOPHYS_', 'PYTEST_'))}
    environment['PYTHONPATH'] = os.pathsep.join([str(FOLDER.parent / 'src'), str(FOLDER), environment.get('PYTHONPATH', '')])
    result = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-rs', '-p', 'no:cacheprovider', str(FOLDER / 'command_continuation_checks.py')],
                            capture_output=True, text=True, env=environment, cwd=FOLDER.parent)
    assert result.returncode == 0, result.stdout + result.stderr
    if skipped := re.search(r'(\d+) skipped', result.stdout):
        pytest.skip(f'{skipped[0]} without the pinned engine or robot model; the other checks passed')


def test_a_moment_is_named_so_that_policy_trials_find_it():
    phases = np.array(['settle'] * 300 + ['push'] * 500 + ['realign'] * 200 + ['push'] * 400)
    ticks = np.array([math.ceil(i / 30 / .002 - 1e-6) for i in range(84)])

    class Recording(dict):
        observation_ticks = ticks
    recording = Recording(tick_phase=phases)
    for tick in ticks[[20, 40, 55, 75]]:
        assert start_tick(recording, **driver.moment_of(recording, tick)) == tick


def killed_the_first_time(job):
    mark = job[0].out / 'tried'
    if not mark.exists():
        mark.touch()
        os.kill(os.getpid(), signal.SIGKILL)
    return job[1], 'worked'


def always_killed(job):
    os.kill(os.getpid(), signal.SIGKILL)


def test_a_killed_process_is_tried_again_and_then_counted_apart(tmp_path):
    (tmp_path / 'states').mkdir()
    job = SimpleNamespace(out=tmp_path, validation=True), 'pile_1/traj_1', 7
    assert driver.in_own_process(job, killed_the_first_time) == ('pile_1/traj_1', 'worked')
    assert not list((tmp_path / 'states').iterdir())
    driver.in_own_process(job, always_killed)
    result = json.loads(driver.state_file(*job).read_text())
    assert result['died'] == [-signal.SIGKILL] * 2 and result['states'] == [] and result['validation']
    assert driver.in_own_process(job, always_killed)[1] == 'done before'


def test_an_attempt_cut_off_in_the_middle_goes_on_with_what_is_missing(tmp_path, monkeypatch):
    (tmp_path / 'states').mkdir()
    args = SimpleNamespace(out=tmp_path, data=tmp_path, validation=False, patience=3., remake=None, early=None, attempts=tmp_path, live=tmp_path / 'CLOSED')
    job, explored = (args, 'attempts/a', 7), []
    path = driver.state_file(*job)
    driver.write_result(path, dict(states=[dict(id='a-1', rows=[dict(saved='kept')])], part=True, validation=False))
    monkeypatch.setattr(driver.demo_recorder, 'engine', lambda **_: None)
    monkeypatch.setattr(driver.planner, 'Arm', lambda _: SimpleNamespace())
    monkeypatch.setattr(driver, 'policy_states', lambda *_: ((None, None, dict(id=f'a-{k}'), None, None) for k in (1, 2)))
    monkeypatch.setattr(driver, 'explore', lambda args, arm, recording, trial, state, *_: explored.append(state['id']) or dict(state, rows=[]))
    assert not driver.is_done(path)
    driver.work(job)
    result = json.loads(path.read_text())
    assert explored == ['a-2'] and [state['id'] for state in result['states']] == ['a-1', 'a-2'] and 'error' not in result
    assert result['states'][0]['rows'] == [dict(saved='kept')] and driver.is_done(path)


def test_every_attempt_gets_one_state_before_any_gets_its_second(tmp_path):
    (tmp_path / 'states').mkdir()
    args, order, here, seen = SimpleNamespace(out=tmp_path), [], threading.Lock(), []
    wanted = dict(a=3, b=1, c=2, d=3)

    def run(job):
        args, name, seed = job
        with here:
            order.append((name, args.this_time))
            seen.append(1)
        time.sleep(.05)
        path = driver.state_file(*job)
        done = len(driver.begun_states(path) or [])
        now = min(wanted[name], done + (args.this_time or 9))
        driver.write_result(path, dict(states=[{}] * now, **({'part': True} if now < wanted[name] else {})))
        with here:
            seen.pop()
        return name, ''
    jobs = [(args, name, 7) for name in wanted]
    results = list(driver.each_once_first(iter(jobs), 3, lambda: 1, run))
    assert order == [('a', 1), ('b', 1), ('c', 1), ('d', 1), ('a', None), ('c', None), ('d', None)] and len(results) == 7
    assert all(driver.is_done(driver.state_file(*job)) and len(json.loads(driver.state_file(*job).read_text())['states']) == wanted[job[1]] for job in jobs)


def test_an_attempt_stops_after_the_states_of_this_time(tmp_path, monkeypatch):
    (tmp_path / 'states').mkdir()
    args = SimpleNamespace(out=tmp_path, data=tmp_path, validation=False, patience=1., remake=None, early=None, attempts=tmp_path, live=tmp_path / 'CLOSED', this_time=1)
    monkeypatch.setattr(driver.demo_recorder, 'engine', lambda **_: None)
    monkeypatch.setattr(driver.planner, 'Arm', lambda _: SimpleNamespace())
    monkeypatch.setattr(driver, 'policy_states', lambda *_: ((None, None, dict(id=f'a-{k}'), None, None) for k in (1, 2, 3)))
    monkeypatch.setattr(driver, 'explore', lambda args, arm, recording, trial, state, *_: dict(state, rows=[]))
    path = driver.state_file(args, 'attempts/a', 7)
    driver.work((args, 'attempts/a', 7))
    assert [state['id'] for state in driver.begun_states(path)] == ['a-1']
    args.this_time = None
    driver.work((args, 'attempts/a', 7))
    assert driver.is_done(path) and [state['id'] for state in json.loads(path.read_text())['states']] == ['a-1', 'a-2', 'a-3']


@pytest.mark.parametrize('rolls, expected', [(0., 1), (.02, 4)])  # A second apart, 15 to 105 frames after the drop.
def test_a_lost_piece_gives_one_moment_as_long_as_it_does_not_move(rolls, expected):
    frames = np.arange(180)  # 30 a second: lifted after 1 s, dropped after 2 s, then it lies still or rolls on.
    bodies = np.tile(np.array([.2, 0., REST, *FLAT]), (180, 1, 1))
    bodies[30:60, 0, 2] += .03
    bodies[60:, 0, 1] = .1 + rolls * (frames[60:] - 60) / 30
    joints = np.zeros((180, 6))
    joints[:, :3] = [.2, 0., REST]
    joints[30:60, 2] += .03
    joints[60:, 2] += .1  # The hand goes on without it, its jaws shut.
    arm = SimpleNamespace(site=lambda q: np.r_[q[:3], 1., 0., 0., 0.])
    recording = SimpleNamespace(command=dict(target_index=0, goal_xy=[.2, -.2]), pile=SimpleNamespace(part_bytes=(BRICK,)))
    shown = np.arange(0, 180, 15)
    taken = [(int(frame / 30 / driver.DT), np.tile(joints[frame], (50, 1))) for frame in shown]
    found = driver.after_pick(arm, joints, bodies, recording, taken, shown, 5)
    assert [name for _, name in found].count('lost') == expected


@pytest.mark.parametrize('beside, most, expected', [(.012, 5, 2), (.012, 3, 1), (.003, 5, 0)])
def test_a_plan_that_lets_go_beside_the_goal_is_answered_before_it_does(beside, most, expected):
    frames = np.arange(240)  # Lifted after 1 s, carried along y from 2 to 4 s, let go after 6 s.
    along = np.clip((frames - 60) / 60, 0, 1) * .1
    bodies = np.tile(np.array([.2, 0., REST, *FLAT]), (240, 1, 1))
    bodies[30:180, 0, 2] += .03
    bodies[:, 0, 1] = along
    joints = np.zeros((240, 6))
    joints[:, 0], joints[:, 1], joints[:, 2] = .2, along, REST
    joints[30:180, 2] += .03
    joints[180:, 5] = .5
    arm = SimpleNamespace(site=lambda q: np.r_[q[:3], 1., 0., 0., 0.])
    recording = SimpleNamespace(command=dict(target_index=0, goal_xy=[.2, .1 + beside]), pile=SimpleNamespace(part_bytes=(BRICK,)))
    shown = np.arange(0, 240, 15)
    taken = [(int(frame / 30 / driver.DT), joints[np.minimum(frame + np.arange(75), 239)]) for frame in shown]
    found = driver.after_pick(arm, joints, bodies, recording, taken, shown, most)
    before = [shown[k] for k, name in found if name == 'about to let go beside']
    assert len(before) == expected and len(found) <= most and all(120 <= frame < 180 for frame in before) and np.all(np.diff(before) >= 30)


def test_moments_near_the_goal_are_held_up_or_set_down_and_let_go(tmp_path):
    poses, joints = np.zeros((6, 2, 7)), np.zeros((6, 6))
    poses[:, 1, 0] = .1, .2, .28, .28, .28, .28
    poses[:, 1, 2] = 0., .05, .04, 0., 0., 0.  # On the table, carried, held near the goal, set down, let go.
    joints[:, 5] = .4, 0., 0., 0., .3, .3
    np.savez(tmp_path / 'a.npz', time_s=np.arange(6) * .1, body_poses_xyz_wxyz=poses, joint_positions_rad=joints)
    recording = SimpleNamespace(command=dict(target_index=1, goal_xy=[.3, 0.]))
    held, down = driver.goal_moments(tmp_path / 'a.npz', recording, [0, 50, 100, 150, 200, 250], .03)
    assert held.tolist() == [False, False, True, False, False, False] and down.tolist() == [False] * 4 + [True] * 2


def scene():
    places = [(.2, 0.), (.2, .06), (.2, -.06), (.16, .1), (.24, .1), (.5, 0.), (.202, .009)]
    return planner.Scene((BRICK,) * len(places), np.array([[x, y, REST, *FLAT] for x, y in places]), [])


def asked(holding=False, own=('push', 0, [.2, -.03])):
    pile = scene()
    centres = np.array([pile.centre(i) for i in range(7)])
    rays = (centres - [.1, 0., .1]) / np.linalg.norm(centres - [.1, 0., .1], axis=1)[:, None]
    return driver.variants(own, pile, [5000] * 4 + [0] + [5000] * 2, rays, holding, driver.COMMANDS, np.random.default_rng(0))


def test_an_attempt_is_repeated_if_its_kept_states_are_missing_or_damaged(tmp_path, capsys):
    motion = dict(requested_joint_targets_rad=np.arange(12.).reshape(6, 2), tick_joint_positions_rad=np.arange(14.).reshape(7, 2) - 2)
    motion['tick_joint_positions_rad'][1:] = motion['requested_joint_targets_rad']

    class Trial:
        def __init__(self):
            self.demo = SimpleNamespace(recorder=SimpleNamespace(requested=[0], q=[motion['tick_joint_positions_rad'][1]]))

        def _tick(self, target):
            self.demo.recorder.requested.append(target)
            self.demo.recorder.q.append(target)
    (tmp_path / 'states').mkdir()
    (tmp_path / 'states/b.states').write_bytes(json.dumps(dict(ticks=[1, 2], bytes=[5, 5], error=None)).encode() + b'\nabc')
    for name in 'ab':
        trial = driver.at_decision(tmp_path, name, None, 4, motion, Trial)
        assert trial.begun_from == 'repeated' and len(trial.demo.recorder.requested) == 4
    assert 'b: its kept states cannot be used' in capsys.readouterr().out


def test_goals_all_round_a_piece_lie_on_opposite_sides():
    pile, rng, found = scene(), np.random.default_rng(1), Counter()
    for piece in range(5):
        for _ in range(10):
            goals = driver.continuation.pushes_around(pile, piece, rng)
            found[len(goals)] += 1
            ways = [np.arctan2(*(np.array(goal) - pile.centre(piece)[:2])[::-1]) for goal in goals]
            apart = [abs((a - b + np.pi) % (2 * np.pi) - np.pi) for a, b in itertools.combinations(ways, 2)]
            assert not goals or max(apart) >= np.radians(110) - 1e-6 and min(apart) >= np.radians(60) - 1e-6
    assert found[2] + found[3] > 10 and not found[1]


def test_a_finger_has_room_behind_a_crowded_piece():
    rng, square = np.random.default_rng(1), np.stack(np.meshgrid(*[np.linspace(-.008, .008, 9)] * 2, [0., .01]), -1).reshape(-1, 3)
    clouds = [square + [.2, 0., 0.], square + [.18, 0., 0.]]  # The neighbour lies 4 mm off towards the robot, where a push outwards would begin.
    pile = SimpleNamespace(clouds=clouds, centre=lambda i: planner.box_centre(clouds[i]), others=lambda i: clouds[1 - i])
    for behind, outwards in ((0., True), (driver.FINGER, False)):
        ways = [np.arctan2(*(np.array(goal) - [.2, 0.])[::-1]) for _ in range(30) for goal in driver.continuation.pushes_around(pile, 0, rng, np.radians(60), behind=behind)]
        assert ways and any(abs(way) < np.radians(30) for way in ways) == outwards


def test_neighbours_are_the_pieces_within_reach_of_a_piece():
    cloud = np.random.default_rng(1).uniform(-.004, .004, (50, 3))
    pile = SimpleNamespace(clouds=[cloud + [x, 0., 0.] for x in (0., .013, -.030, .2)])
    assert driver.neighbours(pile, 0, .010) == [1] and driver.neighbours(pile, 0, .025) == [1, 2] and driver.neighbours(pile, 3, .1) == []


def pushed(lands, waits=False):
    """A failed push along x of a brick at (.2, 0): the hand comes down at ``lands`` within 2 s, 4 s after the beginning; then it stands there."""
    frames = np.arange(300)
    bodies = np.tile(np.array([.2, 0., REST, *FLAT]), (300, 1, 1))
    share = np.clip((frames - 60) / 60, 0, 1)[:, None]
    joints = np.zeros((300, 6))
    joints[:, :3] = (1 - share) * [.2, -.1, .15] + share * lands
    arm = SimpleNamespace(site=lambda q: np.r_[q[:3], 1., 0., 0., 0.])
    recording = SimpleNamespace(command=dict(target_index=0, goal_xy=[.3, 0.]), pile=SimpleNamespace(part_bytes=(BRICK,)))
    shown = np.arange(0, 300, 15)
    taken = [(int(frame / 30 / driver.DT), joints[np.minimum(frame + np.arange(50), 299)]) for frame in shown]
    return shown, driver.push_moments(arm, joints, bodies, recording, taken, shown, 5)


def test_a_push_that_comes_down_wrong_is_answered_before_it_does():
    low, half = REST, np.ptp(planner.surface_points(BRICK), axis=0)[0] / 2
    for lands in ([.2, 0., low + .012], [.2 + half + .010, 0., low], [.2, half + .010, low]):  # On the piece, on the goal's side of it, beside it.
        shown, found = pushed(lands)
        early = [shown[k] for k, name in found if name == 'before a wrong touch']
        assert len(early) >= 2 and max(early) < 120 and len(found) <= 5 and all(abs(a - b) >= 30 for a, b in itertools.combinations([shown[k] for k, _ in found], 2))
    shown, found = pushed([.2 - half - .003, 0., low])  # Right behind it, the jaws' middle being 5 mm further back, where it then does nothing.
    names = [name for _, name in found]
    assert 'before a wrong touch' not in names and names.count('hesitates') == 1


def test_a_push_goes_on_after_a_stroke_that_fell_short():
    frames = np.arange(300)
    x = .2 + .02 * np.clip((frames - 100) / 30, 0, 1) + .02 * np.clip((frames - 200) / 30, 0, 1)  # Two strokes of 20 mm, 60 mm short of the goal.
    bodies = np.tile(np.array([.2, 0., REST, *FLAT]), (300, 1, 1))
    bodies[:, 0, 0] = x
    half = np.ptp(planner.surface_points(BRICK), axis=0)[0] / 2
    joints = np.zeros((300, 6))
    joints[:, :3] = np.c_[x - half - .006 - .03 * np.clip((frames - 135) / 20, 0, 1) * np.clip((185 - frames) / 20, 0, 1), np.zeros(300), np.full(300, REST)]
    arm = SimpleNamespace(site=lambda q: np.r_[q[:3], 1., 0., 0., 0.])
    recording = SimpleNamespace(command=dict(target_index=0, goal_xy=[.3, 0.]), pile=SimpleNamespace(part_bytes=(BRICK,)))
    shown = np.arange(0, 300, 10)
    taken = [(int(frame / 30 / driver.DT), joints[np.minimum(frame + np.arange(50), 299)]) for frame in shown]
    found = driver.stroke_moments(arm, joints, bodies, recording, taken, shown, 8)
    after, at = ([int(shown[k]) for k, name in found if name == kind] for kind in ('after a stroke', 'at the piece'))
    assert len(after) == 2 and 130 <= after[0] <= 150 and 230 <= after[1] <= 250
    assert at and all(frame < 100 or 180 <= frame < 200 for frame in at)
    again = driver.stroke_moments(arm, joints, bodies, recording, taken, shown, 8, used=[k for k, _ in found])
    assert not {k for k, _ in again} & {k for k, _ in found}
    first = driver.stroke_moments(arm, joints, bodies, recording, taken, shown, 8, left=(.07, .09))  # After the first stroke 80 mm are left, after the second 60.
    assert first and {k for k, _ in first} < {k for k, _ in found} and all(130 <= shown[k] < 200 for k, _ in first)


def test_the_way_to_the_next_stroke_keeps_away_from_the_piece():
    piece = planner.surface_points(BRICK)
    piece = piece - [*((piece.min(0) + piece.max(0)) / 2)[:2], piece[:, 2].min()]
    half, top = piece[:, 0].max(), piece[:, 2].max()
    place = lambda x, y, z: np.array([x, y, z, 0., 0., 0.]) - np.r_[planner.JAW_FACE, 0., 0., 0.]
    ball = .002  # The hand is one.
    arm = SimpleNamespace(site=lambda q: np.r_[q[:3], 1., 0., 0., 0.], hits=lambda q, tree: bool(tree.query_ball_point(q[:3] + planner.JAW_FACE, ball)))
    room, low = planner.Room(piece), .004
    before, behind = place(half + .003, 0., low), place(-half - .008, 0., low)
    over = lambda height: [before, place(half + .003, 0., top + height), place(-half - .008, 0., top + height), behind]
    assert room.kept(arm, over(.014)) and not room.kept(arm, over(.006))
    aside = piece[:, 1].max()
    round_it = lambda gap: [before, place(half + .015, 0., low), place(half + .015, aside + gap, low), place(-half - .008, aside + gap, low), behind]
    assert room.kept(arm, round_it(.012)) and not room.kept(arm, round_it(.005))
    assert not room.kept(arm, [before, behind])  # Through the piece, though both ends are allowed: what lies between counts.
    assert room.kept(arm, [behind, place(-half - .030, 0., low), behind])  # Straight back from it.


def test_given_moments_take_the_last_decision_by_then():
    times = [4., 4.5, 5., 5.5]
    assert driver.given_moments(times, [[5.2, 'pushed back'], [4.5, 'pushed back early']]) == {1: 'pushed back early', 2: 'pushed back'}
    assert driver.given_moments(times, [[3.9, 'before the policy began']]) == {}
    assert driver.given_moments(times, [[9., 'first'], [6., 'second']]) == {3: 'first'}  # Two moments of one decision are one state.


def test_a_hand_that_leaves_a_piece_short_of_its_goal_is_called_back():
    frames, half = np.arange(300), np.ptp(planner.surface_points(BRICK), axis=0)[0] / 2
    x = .27 + .018 * np.clip((frames - 60) / 30, 0, 1)  # One stroke, 12 mm short of the goal.
    bodies = np.tile(np.array([.2, 0., REST, *FLAT]), (300, 1, 1))
    bodies[:, 0, 0] = x
    joints = np.zeros((300, 6))
    joints[:, :3] = np.c_[x - half - .006, np.zeros(300), REST + .2 * np.clip((frames - 110) / 120, 0, 1)]  # Then it rises by 200 mm and stays there.
    arm = SimpleNamespace(site=lambda q: np.r_[q[:3], 1., 0., 0., 0.])
    recording = SimpleNamespace(command=dict(target_index=0, goal_xy=[.3, 0.]), pile=SimpleNamespace(part_bytes=(BRICK,)))
    shown = np.arange(0, 300, 5)
    taken = [(int(frame / 30 / driver.DT), joints[np.minimum(frame + np.arange(50), 299)]) for frame in shown]
    moments = lambda **which: driver.stroke_moments(arm, joints, bodies, recording, taken, shown, 6, **which)
    found = moments(left=(.008, .025), leaving=True)
    assert [name for _, name in found] == ['after a stroke', 'leaves its piece', 'gone from its piece']
    after, leaves, gone = (int(shown[k]) for k, _ in found)
    assert 90 <= after <= 110 < leaves < 140 and 165 <= gone <= 190
    assert not moments(left=(.015, .025), leaving=True)
    assert {name for _, name in moments(left=(.008, .025))} == {'after a stroke'}


def test_goals_in_different_directions_include_one_that_suits_the_hand():
    pile, rng, several, round_it = scene(), np.random.default_rng(1), 0, 0
    turned = lambda a, b: abs((a - b + np.pi) % (2 * np.pi) - np.pi)
    for piece in range(5):
        centre = pile.centre(piece)[:2]
        for angle in np.linspace(-np.pi, np.pi, 9)[:-1]:
            hand = np.r_[centre - .03 * np.array([np.cos(angle), np.sin(angle)]), .02]
            for own in (None, [.2, -.2]):
                goals = driver.continuation.pushes_apart(pile, piece, hand, own, rng)
                if not goals:
                    continue
                ways = [np.arctan2(*(np.array(goal) - centre)[::-1]) for goal in goals]
                assert 2 <= len(goals) <= 4 and min(turned(way, angle) for way in ways) <= np.radians(40) + 1e-6
                assert all(turned(a, b) >= np.radians(60) - 1e-6 for a, b in itertools.combinations(ways, 2))
                assert own is None or goals[0] == own
                several += 1
            goals = driver.several_goals(pile, piece, hand, [.2, -.2], rng, 120.)
            assert not goals or max(driver.off_course(hand, pile.centre(piece), goal) for goal in goals) >= np.radians(120)
            round_it += bool(goals)
    assert several > 20 and round_it > 5


def test_pushes_from_above_go_to_opposite_sides():
    pile, rng, found = scene(), np.random.default_rng(1), 0
    for piece in range(5):
        for _ in range(10):
            goals = driver.opposite_pushes(pile, piece, rng)
            assert len(goals) in (0, 2) and len(driver.opposite_pushes(pile, piece, rng, True)) <= 2
            if goals:
                one, two = (np.arctan2(*(np.array(goal) - pile.centre(piece)[:2])[::-1]) for goal in goals)
                assert abs((one - two + np.pi) % (2 * np.pi) - np.pi) >= np.radians(120) - 1e-6
                found += 1
    assert found > 5


def test_a_grasp_is_added_only_for_saved_pushes():
    args = SimpleNamespace(grasp_too=True, only=None, again=[])
    row = lambda command, saved: dict(command=command, saved=saved, kind='straight')
    assert driver.asked_again(args, row('push', 'a/traj_1')) and not driver.asked_again(args, row('push', None)) and not driver.asked_again(args, row('grasp', 'a/traj_1'))


def test_goals_for_the_end_of_a_place_are_below_the_piece_and_on_both_sides():
    pile, rng, found = scene(), np.random.default_rng(1), 0
    for number in range(100):
        centre, lists = planner.box_centre(pile.clouds[3])[:2], driver.end_goals(pile, 3, number, rng)
        ways = [[(np.array(goal) - centre) * 1e3 for goal in goals] for goals in lists]
        assert all(np.linalg.norm(way) <= 3 for way in ways[0]) and all(5 <= np.linalg.norm(way) <= 35 for side in ways[1:] for way in side)
        assert all(one @ other < 0 for one in ways[1] for other in ways[2])
        found += all(ways)
    assert found


def test_one_state_is_asked_about_other_goals_pieces_and_commands():
    groups = asked()
    assert groups[0] == (1, [('push', 0, [.2, -.03], 'own')])
    rows = [row for _, rows in groups[1:] for row in rows]
    assert {row[3] for row in rows} == {'other goal', 'other target', 'other command'} and {row[0] for row in rows} == set(driver.COMMANDS)
    others = {row[1] for row in rows if row[3] == 'other target'}
    assert others and others <= {1, 2, 3}  # Not the one out of the picture, the one out of reach, or the one right beside.


def test_a_held_piece_stays_the_target():
    groups = asked(True, ('place', 0, [.2, -.1]))
    assert {row[1] for _, rows in groups for row in rows} == {0} and {row[0] for _, rows in groups for row in rows} == {'place', 'grasp'}


def test_jaws_that_push_from_one_side_do_not_grip():
    recorder = lambda *forces: SimpleNamespace(_contacts=lambda: ([('arm', link, np.zeros(3), np.array(force)) for link, force in zip(planner.FINGERS, forces)], None))
    assert driver.grips(recorder([1., 0., 0.], [-1., 0., .2])) and not driver.grips(recorder([1., 0., 0.], [.8, .1, 0.]))
