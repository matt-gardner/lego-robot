"""Planner geometry, and one real recording saved, loaded and reproduced tick for tick."""
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip('scipy')
from scipy.spatial import cKDTree

from so101 import arm_planner as planner
from so101.pile_catalog import digest, publish_catalog
from so101.pile_state import load_pile
from so101.trajectory_data import load_trajectory, save_trajectory

ROBOT = Path(os.environ.get('SO101_DATA', '/mnt/dockyard/lego-robot-data/data')) / 'robot/robot-6d84c23507dfb4d2a61217d4f78f64821a04b528e817d146f95735064da59176.json'
FLAT = [1., 0., 0., 0.]
WHEELS = ROBOT.parents[1] / 'engine'


def block(name, *size):
    """A solid ABS box as a catalog part."""
    half, mass = np.asarray(size) / 2, 1050. * float(np.prod(size))
    inertia = [mass / 3 * float(half @ half - h * h) for h in half]
    return json.dumps(dict(
        schema='rust-catalog-part-v1', schema_version=1, part_id=name, units=dict(length='m', mass='kg', inertia='kg*m^2'),
        frame=dict(up='+Z', handedness='right', metres_per_ldu=.0004, ldraw_to_body=[[1, 0, 0], [0, 0, 1], [0, -1, 0]]),
        inertial=dict(mass_kg=mass, center_of_mass_m=[0., 0., 0.], principal_axes_wxyz=FLAT, diagonal_kg_m2=inertia, model='uniform'),
        material=dict(density_kg_m3=1050., friction=.5, measured=False),
        shapes=[dict(kind='box', pose=dict(xyz=[0., 0., 0.], quat=FLAT), half_extents_m=half.tolist())], provenance=dict(source='test'))).encode()


BRICK, SLAB = block('brick', .016, .008, .0096), block('slab', .032, .008, .0096)
REST = planner.TABLE_Z + .0048


def test_placement_puts_the_target_where_asked_and_keeps_the_pile_rigid():
    poses = np.array([[.1, .02, REST, *FLAT], [.13, -.01, REST, math.cos(.3), 0., 0., math.sin(.3)]])
    scene = planner.place_scene((BRICK, SLAB), poses, [([.2, 0., 0.], [.01, .02, .03])], 1, 1.1, .21, .7)
    centre = scene.centre(1)
    np.testing.assert_allclose([math.atan2(centre[1], centre[0]), np.hypot(*centre[:2])], [1.1, .21], atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(scene.poses[0, :3] - scene.poses[1, :3]), np.linalg.norm(poses[0, :3] - poses[1, :3]))
    np.testing.assert_allclose(np.linalg.norm(scene.walls[0][0] - scene.poses[1, :3]), np.linalg.norm(np.array([.2, 0., 0.]) - poses[1, :3]))
    np.testing.assert_allclose(planner.rotation(scene.poses[0, 3:]), planner.rotation([math.cos(.35), 0., 0., math.sin(.35)]), atol=1e-12)


def test_a_tube_cut_off_under_a_slope_does_not_reach_through_it():
    lean, inner = math.atan(.5), .000358  # The slope's inner face; the tube hangs along z and would pass it by 2 mm.
    normal = [0., -math.sin(lean), math.cos(lean)]
    tube = dict(kind='annular_tube', pose=dict(xyz=[0., -.012, -.0068], quat=[0., 1., 0., 0.]), outer_radius_m=.0032, inner_radius_m=.0024, half_length_m=.0028)
    whole, cut = (planner.surface_points(json.dumps(dict(shapes=[dict(tube, end_clip_planes=planes)])).encode())
                  for planes in ([], [dict(normal=normal, offset_m=inner)]))
    assert (whole @ normal).max() > inner + .001 and (cut @ normal).max() < inner + 1e-9
    np.testing.assert_allclose(cut[:, :2], whole[:, :2])  # Shortened along its axis only.
    side = planner.surface_points(json.dumps(dict(shapes=[dict(tube, end_clip_planes=[dict(normal=[1., 0., 0.], offset_m=.002)])])).encode())
    assert side[:, 0].max() < .002 + 1e-9 and np.isfinite(side).all()


def test_grasps_run_along_the_piece_and_need_a_narrow_side():
    cloud = planner.surface_points(SLAB) + [.2, 0., REST]
    across, along = list(planner.grasp_sites(cloud, math.pi / 2)), list(planner.grasp_sites(cloud, 0.))
    assert along == []  # 32 mm does not fit the jaws.
    offsets = np.array([site[0] - .2 for site in across])
    assert abs(offsets[0]) < 1e-9 and offsets.min() < -.011 and offsets.max() > .011


def test_a_leaning_piece_is_grasped_only_while_its_sides_stay_steep():
    def sites(degrees):
        half = math.radians(degrees) / 2
        return list(planner.grasp_sites(planner.surface_points(SLAB) @ planner.rotation([math.cos(half), math.sin(half), 0., 0.]).T + [.2, 0., .01], math.pi / 2))
    assert all(sites(angle) for angle in (0, 4, 8, 12)) and not any(sites(angle) for angle in (20, 35, 45))


def test_pickups_prefer_pieces_that_stand_up_and_pushes_prefer_flat_ones():
    tile, brick, z = block('tile', .016, .008, .0032), block('brick', .016, .008, .0096), planner.TABLE_Z
    lean = [math.cos(.3), 0., math.sin(.3), 0.]
    poses = np.array([[0, 0, z + .0016, *FLAT], [.05, 0, z + .0048, *FLAT], [.1, 0, z + .0112, *FLAT], [.15, 0, z + .0059, *lean]])
    clouds = planner.Scene((tile, brick, tile, tile), poses, []).clouds
    assert [planner.lies_low(cloud) for cloud in clouds] == [True, False, False, False]
    rng = np.random.default_rng(0)
    first = {command: np.mean([planner.target_order(clouds, command, rng)[0] == 0 for _ in range(2000)])
             for command in ('view', 'grasp', 'place', 'push')}
    assert .2 < first['view'] < .3 and first['push'] > .7
    assert all(.01 < first[command] < .06 for command in ('grasp', 'place'))  # Rare, never banned.
    assert sorted(planner.target_order(clouds, 'grasp', rng)) == [0, 1, 2, 3]


def test_pieces_above_are_counted_but_do_not_forbid_a_target():
    poses = np.array([[.2, 0., REST, *FLAT], [.21, 0., REST + .0096, *FLAT], [.3, 0., REST, *FLAT]])
    scene = planner.Scene((SLAB, BRICK, BRICK), poses, [])
    assert [planner.covered(scene, i) for i in range(3)] == [1, 0, 0]


def test_small_pieces_in_the_middle_of_a_large_tilted_plate_lie_on_it():
    found = json.loads((Path(__file__).parent / 'fixtures/plate_with_two_pieces_on_it.json').read_text())  # Recorded: the first is the plate.
    parts, poses = tuple(json.dumps(part) for part in found['parts']), np.array(found['poses'])
    assert [planner.covered(planner.Scene(parts, poses, []), i) for i in range(3)] == [2, 0, 0]
    beside = poses.copy()
    beside[1:, 0] += .15
    assert planner.covered(planner.Scene(parts, beside, []), 0) == 0


@pytest.fixture(scope='module')
def arm():
    from so101 import demo_recorder

    if importlib.util.find_spec('legophys') is None:  # Importing it here would fix the engine's settings too early.
        pytest.skip('the physics engine is not installed')
    if not ROBOT.is_file():
        pytest.skip('robot model is not mounted')
    try:
        demo_recorder.engine(wheels=WHEELS)
    except RuntimeError as error:
        pytest.skip(str(error))
    return planner.Arm(str(ROBOT))


def demo_recorder_of(arm, scene):
    from so101 import demo_recorder

    return demo_recorder.Demonstration(arm, scene, 'grasp', 0, {})


def test_a_covered_piece_is_planned_by_its_free_end(arm):
    poses = np.array([[.2, 0., REST, *FLAT], [.205, 0., REST + .0096, *FLAT]])
    scene = planner.Scene((SLAB, block('cover', .016, .024, .0096)), poses, [])
    plan = planner.plan(arm, scene, 'grasp', 0, np.random.default_rng(0))
    assert arm.site(np.r_[plan['at'], planner.CLOSED])[0] < .197
    assert arm.clear([np.r_[plan['above'], arm.opened], np.r_[plan['at'], arm.opened]], cKDTree(scene.others(0)))


def test_a_hand_that_let_go_far_out_rises_leaning_only_where_it_cannot_rise_upright(arm, monkeypatch):
    upright_fails = 0
    for radius in np.arange(.15, .34, .005):
        at = arm.ik([radius, 0., planner.TABLE_Z + .01], 0., arm.home)
        if at is None:
            continue
        joints = np.r_[at, arm.opened]
        monkeypatch.setattr(arm, 'slanted', False)
        upright = arm.up_from(joints, 0., joints)
        monkeypatch.setattr(arm, 'slanted', True)
        risen = arm.up_from(joints, 0., joints)
        if upright is not None:
            assert np.array_equal(risen, upright)  # Whatever worked before stays exactly as it was.
            continue
        upright_fails += 1
        assert risen is not None
        moved = arm.site(np.r_[risen, arm.opened])[:3] - arm.site(joints)[:3]
        assert moved[2] > .018 and np.linalg.norm(moved[:2]) < .002
    assert upright_fails


def test_poses_that_jam_the_hand_against_the_arm_are_not_reached(arm):
    def reaches(radius, heading):
        site = np.array([radius, 0., .0064])
        at = arm.ik(site, heading, arm.home)
        above = arm.ik(site + [0, 0, .05], heading, np.r_[at, 0.])
        return arm.reaches([np.r_[above, 0.], np.r_[at, 0.]])
    assert not reaches(.15, math.pi / 2) and reaches(.15, 0.) and reaches(.2, math.pi / 2)


def test_the_wrist_does_not_turn_through_the_arms_own_shoulder(arm):
    near = np.radians([-48., -22., 55., 62., 0., -9.])  # Close to the base, where the wrist camera meets the shoulder at turns of 60 to 120 degrees.
    turned = lambda degrees: np.r_[near[:4], math.radians(degrees), near[5]]
    assert not arm.jams(turned(0)) and arm.jams(turned(90)) and not arm.jams(turned(150))
    assert arm.passes_itself([turned(-30), turned(30)])
    assert not arm.passes_itself([turned(0), turned(150)])  # Both ends are free, the way is not.
    assert arm.passes_itself([turned(75), turned(0)])  # A hand that is caught there may get away,
    assert not arm.passes_itself([turned(75), turned(0), turned(75)])  # but not go back.


def test_no_joint_is_told_to_turn_faster_than_it_can_follow(arm):
    scene = planner.Scene((SLAB,), np.array([[.2, .1, REST, *FLAT]]), [])
    recorder = demo_recorder_of(arm, scene).recorder
    away = np.r_[arm.home[:4], arm.home[4] + 2.5, arm.home[5]]
    recorder.move([away], .5)
    orders = np.asarray(recorder.requested)
    np.testing.assert_allclose(orders[-1], away, atol=1e-6)
    assert np.abs(np.diff(orders[:, :5], axis=0)).max() / .002 <= math.pi * 1.01 and recorder.behind() < 20
    before = len(recorder.requested)
    recorder.move([arm.home], 8.)  # Slow enough already: as long as asked for.
    assert len(recorder.requested) - before == 4000


def test_an_outcome_does_not_count_if_a_joint_was_held_up(arm):
    demo = demo_recorder_of(arm, planner.Scene((SLAB,), np.array([[.2, .1, REST, *FLAT]]), []))
    demo.recorder.move([np.radians([-48., -22., 55., 62., 0., -9.])], 3.)
    assert demo.with_camera(True, {})[0]
    demo.recorder.move([np.radians([-48., -22., 55., 62., 150., -9.])], 3.)  # Into the shoulder.
    success, report = demo.with_camera(True, {})
    assert not success and report['behind_deg'] > 20 and report['failure'] == 'a joint did not follow its order'


def test_tall_pieces_may_be_pushed_and_leaning_pieces_placed(arm):
    half = math.radians(25) / 2
    tall, slab = [.2, 0., planner.TABLE_Z + .01, *FLAT], [.2, .06, .006, math.cos(half), math.sin(half), 0., 0.]
    scene = planner.Scene((block('tall', .008, .008, .02), SLAB), np.array([tall, slab]), [])
    assert len(planner.plan(arm, scene, 'push', 0, np.random.default_rng(0))['goal']) == 2
    assert len(planner.plan(arm, scene, 'place', 1, np.random.default_rng(0))['goal']) == 2


def test_flat_pieces_are_gripped_across_their_narrow_side(arm):
    poses = np.array([[.2, 0., planner.TABLE_Z + .0016, *FLAT], [.2, .1, REST, *FLAT]])
    scene = planner.Scene((block('tile', .016, .008, .0032), BRICK), poses, [])
    for seed in range(4):
        heading = planner.plan(arm, scene, 'grasp', 0, np.random.default_rng(seed))['heading']
        assert abs(math.sin(heading)) > .99  # Across y, the 8 mm side.


def test_the_swinging_jaw_stays_off_the_table_on_flat_pieces(arm):
    tile = np.array([[.2, 0., planner.TABLE_Z + .0016, *FLAT], [.2, .1, REST, *FLAT]])
    plan = planner.plan(arm, planner.Scene((block('tile', .024, .008, .0032), BRICK), tile, []), 'grasp', 0, np.random.default_rng(0))
    near = plan['meets'] + .05
    for q, jaws in ((plan['at'], (plan['opened'], near)), (plan['grip'], (plan['meets'],))):
        site = arm.site(np.r_[q, planner.CLOSED])
        for jaw in np.linspace(jaws[0], jaws[-1], 5):
            assert site[2] - arm.finger_drop(planner.rotation(site[3:]), float(jaw)) > planner.TABLE_Z + .0003
    assert arm.site(np.r_[plan['grip'], planner.CLOSED])[2] < arm.site(np.r_[plan['at'], planner.CLOSED])[2] + 1e-6


def test_a_place_puts_the_middle_of_a_piece_at_the_goal_wherever_its_catalog_origin_lies(arm, tmp_path):
    from so101 import demo_recorder

    off = json.loads(SLAB)  # A slab whose origin lies 14 mm from its middle.
    off['part_id'], off['shapes'][0]['pose']['xyz'], off['inertial']['center_of_mass_m'] = 'off', [.014, 0., 0.], [.014, 0., 0.]
    off = json.dumps(off).encode()
    data = tmp_path / 'data'
    catalog, _ = publish_catalog(data / 'catalog/rust-pile-catalogs', {'off': digest(off), 'brick': digest(BRICK)}, lambda name: dict(off=off, brick=BRICK)[name])
    folder = data / 'piles/pile_0001'
    folder.mkdir(parents=True)
    (folder / 'pile.json').write_text(json.dumps(dict(catalog_id=catalog, plan=[dict(part_id='off'), dict(part_id='brick')],
                                                      final_poses_xyzwxyz=[[0., 0., REST, *FLAT], [.05, .03, REST, *FLAT]])))
    pile = load_pile(folder)
    scene = planner.place_scene(pile.part_bytes, pile.poses, [], 0, .3, .2, .3)
    plan = planner.plan(arm, scene, 'place', 0, np.random.default_rng(0))
    doc, channels, report = demo_recorder.record(arm, pile, scene, 'place', 0, plan, {})
    assert doc['success'] and report['goal_error_mm'] < 5 and report['carried_along_mm'] == 0, report
    last = channels['body_poses_xyz_wxyz'][-1, 0]
    assert np.linalg.norm(last[:2] - plan['goal']) > .01  # The origin is not what was brought there.
    new = load_trajectory(save_trajectory(data / 'trajectories', doc, channels), robots=ROBOT.parent).validate()
    assert new.command == doc['command'] and new.command['goal_point'] == 'resting box centre'

    # The same motion as an older recording has it: a goal for the origin, and no mark.
    shift = planner.resting_centre(off, last)[:2] - last[:2]
    old_doc = dict(doc, trajectory_id='traj_old', command=dict(phrase='place', target_index=0, goal_xy=(np.array(plan['goal']) - shift).tolist()))
    old = load_trajectory(save_trajectory(data / 'trajectories', old_doc, channels), robots=ROBOT.parent).validate()
    np.testing.assert_allclose(old.command['goal_xy'], plan['goal'], atol=1e-12)
    for saved in (new, old):
        success, again, error = demo_recorder.replay(arm, saved)
        assert success and error == 0. and again == pytest.approx(report)


def test_only_pieces_that_keep_their_place_in_the_hand_count_as_carried_along():
    frames, turn = 101, np.linspace(0, 1., 101)
    hands = np.array([[.2 * math.cos(a), .2 * math.sin(a), .1, math.cos(a / 2), 0., 0., math.sin(a / 2)] for a in turn])
    with_hand = lambda x, y: np.stack([planner.rotation(h[3:]) @ [x, y, -.02] + h[:3] for h in hands])
    dropped = with_hand(.03, 0.)
    dropped[30:] = dropped[30]
    pushed = np.c_[.2 + np.linspace(0, .1, frames), np.zeros((frames, 2))]  # Moves, but not with the hand.
    bodies = np.zeros((frames, 5, 7))
    bodies[..., 3] = 1.
    bodies[..., :3] = np.stack([with_hand(0., 0.), with_hand(0., .03), dropped, pushed, np.full((frames, 3), .1)], 1)
    ways = planner.carried_along(hands, bodies, 0)
    np.testing.assert_allclose(ways, [.2, .203, .23 * .29, 0., 0.], atol=.004)
    assert ways[1] > planner.CARRIED_ALONG > ways[2]


def test_pushes_take_a_free_piece_to_open_table_past_the_others(arm):
    beside = np.array([[.2, 0., REST, *FLAT], [.2, .04, REST, *FLAT]])
    scene = planner.Scene((SLAB, BRICK), beside, [])
    goals = []
    for seed in range(12):
        plan = planner.plan_push(arm, scene, 0, np.random.default_rng(seed))
        shift = np.subtract(plan['goal'], scene.centre(0)[:2])
        other = cKDTree(scene.clouds[1][:, :2])
        assert other.query(scene.clouds[0][:, :2] + shift)[0].min() >= planner.PUSH_GAP and plan['goal_gap'] >= planner.PUSH_GAP
        assert min(other.query(scene.clouds[0][:, :2] + shift * s)[0].min() for s in np.linspace(0, 1, 40)) > .001
        goals.append(np.linalg.norm(shift))
    assert max(goals) > min(goals) + .02
    on_top = planner.Scene((SLAB, BRICK), np.array([[.2, 0., REST, *FLAT], [.2, 0., REST + .0096, *FLAT]]), [])
    with pytest.raises(planner.NoPlan, match='on top'):
        planner.plan_push(arm, on_top, 0, np.random.default_rng(0))


def test_most_pushes_take_a_near_goal_with_full_room(arm, monkeypatch):
    scene = planner.Scene((SLAB, BRICK), np.array([[.2, 0., REST, *FLAT], [.2, .04, REST, *FLAT]]), [])

    def far(share):
        monkeypatch.setattr(planner, 'ANY_LENGTH_SHARE', share)
        plans = [planner.plan_push(arm, scene, 0, np.random.default_rng(seed)) for seed in range(12)]
        return sum(np.linalg.norm(np.subtract(p['goal'], scene.centre(0)[:2])) > planner.PUSH_NEAR or p['goal_gap'] < planner.CLEAR_GAP for p in plans)

    assert far(0) == 0 < far(1)


def test_strokes_slant_where_the_straight_way_is_impossible(monkeypatch):
    monkeypatch.setattr(planner, 'push_stroke', lambda arm, cloud, centre, goal, seed, pieces, quarters: goal if goal[1] < 0 else None)
    slanted = planner.next_stroke(None, None, np.array([.2, 0., 0.]), [.25, .001], (0,))  # Straight on is impossible here.
    assert slanted[1] < 0 and np.linalg.norm(slanted - [.25, .001]) < .05
    monkeypatch.setattr(planner, 'push_stroke', lambda arm, cloud, centre, goal, seed, pieces, quarters: goal if pieces is None or goal[1] < 0 else None)
    seen = [planner.next_stroke(None, None, np.array([.2, 0., 0.]), [.25, .001], (0,), pieces)[1] for pieces in (None, 'pile')]
    assert seen[0] > 0 > seen[1]  # A slanted stroke that spares the camera comes before the straight one.


def test_steering_heads_for_the_goal_and_pushes_past_the_side_the_piece_turns_to():
    centre, aim = np.array([.2, 0.]), np.array([.2, .1])
    straight = planner.steer(0., centre, aim, 0.)
    assert straight == pytest.approx(math.pi / 2)
    left, right, far = (planner.steer(beside, centre, aim, 0.) - straight for beside in (.004, -.004, .03))
    assert left == pytest.approx(-right) and .3 < left < .8 and far == pytest.approx(planner.STEER_MOST)
    assert planner.steer(.01, aim - [0., .005], aim, .7) == .7  # Too near for a bearing.


@pytest.mark.parametrize('lessons, most', ((False, 2), (True, 3)))  # Without standing still before it, the first stroke slides past the tile's end twice.
def test_a_push_on_open_table_takes_few_strokes_and_ends_at_the_goal(arm, monkeypatch, lessons, most):
    from so101 import demo_recorder

    monkeypatch.setattr(arm, 'lessons', lessons)

    tile = block('tile', .032, .008, .0032)
    lying = [math.cos(.5), 0., 0., math.sin(.5)]  # Askew, so the jaws meet it off its middle and it turns.
    for part, pose, goal in ((tile, [.19, -.03, planner.TABLE_Z + .0016, *lying], [.2, .11]), (SLAB, [.2, 0., REST, *FLAT], [.16, .12])):
        scene = planner.Scene((part,), np.array([pose]), [])
        plan = dict(planner.push_from(arm, scene.clouds[0], scene.centre(0), goal, arm.home), goal=goal)
        np.testing.assert_allclose(plan['aim'], goal)
        demo = demo_recorder.Demonstration(arm, scene, 'push', 0, plan)
        success, report = demo.run()
        assert success and report['goal_error_mm'] < 6 and report['lifts'] == 0 and report['strokes'] <= most, report


def test_a_stroke_that_would_press_the_hand_against_the_shoulder_ends_and_another_side_is_taken(arm, monkeypatch):
    from so101 import demo_recorder

    monkeypatch.setattr(arm, 'lessons', False)  # The loops' pushes do without this so far.
    began = np.r_[.87471, -.42265, .93955, 1.02188, 2.06872, planner.CLOSED]  # Free of itself, but not once the hand has steered on: it would climb the shoulder and pass over the brick.
    here, goal = arm.site(began), np.array([.19969, .07344])
    heading = 2 * math.atan2(here[6], here[3])
    above = np.r_[arm.ik(here[:3] + [0, 0, .05], heading, began), planner.CLOSED]
    scene = planner.Scene((block('brick', .016, .016, .0096),), np.array([[.12614, -.08886, REST, *FLAT]]), [])
    demo = demo_recorder.Demonstration(arm, scene, 'push', 0, dict(above=above, path=[began], heading=heading, aim=goal, goal=goal.tolist()))
    recorder, tick, folded = demo.recorder, demo.recorder.tick, []

    def watched():
        tick()
        if recorder.phase == 'push' and not len(recorder.requested) % 10:
            folded.append(arm.jams(recorder.request))
    recorder.tick = watched
    success, report = demo.run()
    assert report['ends'][0] == 'blocked by the arm itself' and not any(folded)
    assert success and report['goal_error_mm'] < 8 and len(report['ends']) <= 3, report


def test_the_jaws_go_round_a_piece_on_the_table_unless_something_stands_there(arm):
    centre, cloud = np.array([.2, 0., REST]), planner.surface_points(BRICK) + [.2, 0., REST]
    first, then = (planner.push_stroke(arm, cloud, centre, goal, arm.home) for goal in ([.2, .05], [.24, .03]))
    q = np.asarray(first['path'][0])
    way = planner.around(arm, q, then, cloud, centre, np.empty((0, 3)))
    sites = np.array([arm.site(joints)[:3] for joints in (q, *way)])
    assert np.ptp(sites[:, 2]) < .002 and np.linalg.norm(sites[-1] - arm.site(then['path'][0])[:3]) < .001
    in_the_way = planner.surface_points(BRICK) + [*sites[len(sites) // 2, :2], REST]
    assert planner.around(arm, q, then, cloud, centre, in_the_way) is None


def test_a_push_reports_what_it_did_to_the_other_pieces():
    from types import SimpleNamespace
    from so101 import demo_recorder

    demo = object.__new__(demo_recorder.Demonstration)
    before = np.array([[.2, 0., REST, *FLAT], [.2, -.05, REST, *FLAT]])
    demo.scene, demo.target, demo.cloud = planner.Scene((SLAB, SLAB), before, []), 0, planner.surface_points(SLAB)
    demo.world = SimpleNamespace(poses=lambda: [[.2, .1, REST, *FLAT], [.2, -.09, REST, *FLAT]])
    demo.recorder = SimpleNamespace(start=before.tolist())
    width = np.ptp(demo.cloud[:, 1]) * 1e3
    report = demo.surroundings()
    assert (report.pop('ends'), report.pop('lifts')) == ((), 0)
    assert report == pytest.approx(dict(room_mm=190 - width, others_moved_mm=40, strokes=0, stuck=False), abs=.5)


def test_a_share_of_place_goals_lies_beside_other_pieces_without_overlapping_them(arm, monkeypatch):
    poses = np.array([[.2, 0., REST, *FLAT], [.2, .06, REST, *FLAT]])
    scene, command = planner.Scene((SLAB, BRICK), poses, []), 'place'

    def gaps(share):
        monkeypatch.setattr(planner, 'CLOSE_SHARE', share)
        plans = [planner.PLANNERS[command](arm, scene, 0, np.random.default_rng(seed)) for seed in range(12)]
        moved = [scene.clouds[0][:, :2] + np.subtract(plan['goal'], scene.centre(0)[:2]) for plan in plans]
        return [cKDTree(scene.clouds[1][:, :2]).query(cloud)[0].min() for cloud in moved], [plan['goal_gap'] for plan in plans]

    (_, open_gaps), (measured, close_gaps) = gaps(0.), gaps(1.)
    assert np.median(close_gaps) <= planner.CLOSE < np.median(open_gaps)
    assert min(measured) > .002


def test_push_strokes_start_at_the_piece_itself_and_stay_out_of_the_arms_fold(arm):
    slab = planner.surface_points(SLAB) + [.2, 0., REST]
    hook = planner.surface_points(BRICK) + [.12, .06, REST]  # Widens the outline toward the arm, off the line of the push.
    centre = np.array([.2, 0., REST])
    plain, bent = (planner.push_stroke(arm, cloud, centre, [.23, 0.], arm.home) for cloud in (slab, np.vstack([slab, hook])))
    ends = [[arm.site(stroke['path'][i])[0] for i in (0, -1)] for stroke in (plain, bent)]
    np.testing.assert_allclose(ends[0], ends[1], atol=.002)
    assert .16 < ends[0][0] < .184 and abs(ends[0][1] - ends[0][0] - .036) < .002  # Off the near edge; gap plus 30 mm of travel.
    assert planner.push_stroke(arm, slab - [.06, 0., 0.], centre - [.06, 0., 0.], [.17, 0.], arm.home) is None


def test_the_jaw_contact_is_found_for_shallow_grips_and_absent_beside_the_piece(arm):
    cloud = planner.surface_points(block('brick', .008, .016, .0096))
    site, piece = next(planner.grasp_sites(cloud, 0.)), cKDTree(cloud)
    deep, shallow, over = (arm.contact(site + [0., 0., up], np.eye(3), piece) for up in (0., .009, .012))
    assert deep > planner.CLOSED + .05 and abs(shallow - deep) < .03 and over is None


@pytest.mark.parametrize('waypoints', (1, 2))
def test_moving_to_a_view_is_never_labelled_as_settling(waypoints):
    from so101 import demo_recorder

    class Moves(Exception):
        pass

    class FakeRecorder:
        phase, seen = 'settle', []

        def move(self, path, seconds):
            self.seen.append(self.phase)

        def hold(self, seconds):
            raise Moves

    demo = object.__new__(demo_recorder.Demonstration)
    demo.recorder, demo.plan = FakeRecorder(), dict(path=[np.zeros(6)] * waypoints)
    demo.recorder.seen = []
    with pytest.raises(Moves):
        demo.view()
    assert demo.recorder.seen == ['approach'] * waypoints


def test_outcomes_can_be_measured_without_running_the_scripted_motion():
    from types import SimpleNamespace
    from so101 import demo_recorder

    def demo(goal, position, touching=(), pinched=0, supported=0, gripped=(700, 700), rise=.09, lift=None):
        world = SimpleNamespace(poses=lambda: [[*position, *FLAT]], arm_poses=lambda: [[0., 0., 0., *FLAT]] * 6)
        made = object.__new__(demo_recorder.Demonstration)
        made.world, made.target, made.plan, made.cloud = world, 0, dict(goal=goal), planner.surface_points(SLAB)
        made.start = np.array([.2, 0., REST, *FLAT])
        observations = [(0., 'lift', None, world.arm_poses(), [[*lift, *FLAT]])] if lift else [(0., 'rest', None, world.arm_poses(), world.poses())]
        made.recorder = SimpleNamespace(touching=set(touching), support=[1.], pinched=pinched, supported=supported, gripped=dict(zip((4, 5), gripped)),
                                        held_ticks=700, least_rise=rise, observations=observations)
        return made

    there, rest = [.23, 0.], np.array([.23, 0., REST, *FLAT])
    assert demo(there, [.23, 0., REST]).place_result(rest)[0]
    assert not demo(there, [.23, 0., REST], touching=[4]).place_result(rest)[0]
    assert not demo(there, [.245, 0., REST]).place_result(np.array([.245, 0., REST, *FLAT]))[0]
    assert not demo(there, [.23, 0., REST]).place_result(rest + [.001, 0, 0, 0, 0, 0, 0])[0]  # Still moving.
    first = np.array([.2, 0., REST])
    assert demo(there, [.225, 0., REST]).push_result(first)[0]
    assert not demo(there, [.225, 0., REST], pinched=1).push_result(first)[0]
    assert not demo(there, [.215, 0., REST]).push_result(first)[0]
    assert demo(None, [.2, 0., .1]).grasp_result(np.array([.2, 0., .1]))[0]
    assert not demo(None, [.2, 0., .1]).grasp_result(np.array([.203, 0., .1]))[0]
    assert not demo(None, [.2, 0., .1], supported=1).grasp_result(np.array([.2, 0., .1]))[0]
    held = np.array([.2, 0., .1])
    assert demo(None, held, lift=[.2, 0., .09]).grasp_result(held)[0]
    for wrong in (dict(gripped=(700, 0)), dict(gripped=(0, 0)), dict(rise=.0), dict(lift=[.2, 0., .04])):  # Still, but not in the hand.
        assert not demo(None, held, **wrong).grasp_result(held)[0]


def test_the_engine_reuses_pieces_at_rest_while_the_recorder_measures(arm):
    from so101 import demo_recorder

    scene = planner.Scene((SLAB, BRICK), np.array([[.2, 0., REST, *FLAT], [.2, .1, REST, *FLAT]]), [])
    world = demo_recorder.build_world(arm.robot, scene.parts, scene.poses, [])
    recorder = demo_recorder.Recorder(world, 0, 'grasp')  # Turns the impulse ledger on, which once switched reuse off.
    recorder.hold(.5)
    if hasattr(world, 'rest_counts'):  # Builds before 0.7.
        reused, solved = world.rest_counts()
        assert reused > solved
    else:
        assert world.pieces_left_out() == 2


@pytest.mark.parametrize('settings, solver', ((None, '0'), ({'LEGOPHYS_PROFILE': 'exact', 'LEGOPHYS_STICK_R1': '1'}, '30')))
def test_a_process_keeps_the_engine_settings_it_started_with(arm, settings, solver):
    """Recordings that do not name the solver setting were made with 30; both kinds need their own process."""
    script = f'''
from so101 import demo_recorder as d
usual = {{name: value for name, value in d.OLD_SETTINGS.items() if name != 'LEGOPHYS_STICK_FILTER'}}  # Which came a build later.
def recorded(settings):
    return dict(native_sha256='51baca86947c6c8f3d20f200419da453187bb405010b63c70a4e6e29bb72e306', settings=settings or usual)
assert 'STICK_DESAXCE={solver} ' in d.engine(recorded({settings!r}), {str(WHEELS)!r}).CONFIG
d.engine()
other = None if {settings!r} else dict(LEGOPHYS_PROFILE='exact', LEGOPHYS_STICK_R1='1')
for refused in (lambda: d.engine(recorded(other)), lambda: d.record(None, None, None, 'grasp', 0, {{}}, {{}})):  # New recordings need the newest build.
    try:
        refused()
    except d.EngineSettings:
        continue
    raise SystemExit('mixed settings were accepted')
'''
    environment = {name: value for name, value in os.environ.items() if not name.startswith('LEGOPHYS_')}
    environment['PYTHONPATH'] = str(Path(planner.__file__).parents[1])
    subprocess.run([sys.executable, '-c', script], check=True, env=environment)


def test_starting_poses_come_back_exactly_even_when_the_engine_would_round_them_again(arm):
    from so101 import demo_recorder

    legophys, turns = demo_recorder.engine(), np.random.default_rng(0).normal(size=(60, 4))
    poses = [[.2 + .03 * (i % 8), .05 * (i // 8) - .2, .3, *(turn / np.linalg.norm(turn))] for i, turn in enumerate(turns)]

    def once(poses):
        world = legophys.World.from_compiled(arm.robot.doc['mjcf_source'], json.dumps(dict(arm.robot.doc['description'], dt=demo_recorder.DT)))
        for pose in np.asarray(poses).tolist():
            world.add_catalog_part(BRICK.decode(), pose[:3], pose[3:])
        return np.asarray(world.poses(), float)

    saved = once(poses)
    assert not np.array_equal(once(saved), saved)  # Some are rounded a second time.
    np.testing.assert_array_equal(demo_recorder.build_world(arm.robot, [BRICK] * len(saved), saved, [], saved=True).poses(), saved)


@pytest.mark.parametrize('command', ('grasp', 'place', 'push'))
def test_quick_contact_reads_leave_every_verdict_unchanged(arm, monkeypatch, command):
    """Each reading of the target's contacts must equal the full ledger's to the last bit, so nothing judged by them can differ."""
    from so101 import demo_recorder

    scene = planner.Scene((SLAB, BRICK), np.array([[.2, 0., REST, *FLAT], [.2, .06, REST, *FLAT]]), [])
    plan, quick, kinds = planner.plan(arm, scene, command, 0, np.random.default_rng(0)), demo_recorder.Recorder._contacts, set()

    class Ledger:
        """The world as older engine builds offer it."""
        def __init__(self, world):
            self.impulse_ledger = world.impulse_ledger

    def both(recorder):
        contacts, gravity = quick(recorder)
        world, recorder.world = recorder.world, Ledger(recorder.world)
        full, weight = quick(recorder)
        recorder.world = world
        assert [row[:2] for row in contacts] == [row[:2] for row in full]
        for fast, slow in zip(contacts, full):
            np.testing.assert_array_equal(fast[2:], slow[2:])
        np.testing.assert_array_equal(gravity, weight)
        kinds.update(row[0] for row in contacts)
        return contacts, gravity

    monkeypatch.setattr(demo_recorder.Recorder, '_contacts', both)
    demo = demo_recorder.Demonstration(arm, scene, command, 0, plan)
    measure = demo_recorder.Recorder._measure

    def measured(recorder):
        measure(recorder)
        if len(recorder.requested) % 10 == 0:
            recorder._contacts()  # Also while pushing, where the verdict reads them only when both jaws touch.

    monkeypatch.setattr(demo_recorder.Recorder, '_measure', measured)
    try:
        demo.run()
    except demo_recorder.Failed:
        pass
    assert {'arm', 'static'} <= kinds


def test_saved_recording_contains_everything_needed_to_reproduce_it(arm, tmp_path, monkeypatch):
    from so101 import demo_recorder

    tmp_path = tmp_path / 'data'
    catalog, _ = publish_catalog(tmp_path / 'catalog/rust-pile-catalogs', {'brick': digest(BRICK), 'slab': digest(SLAB)},
                                 lambda name: dict(brick=BRICK, slab=SLAB)[name])
    folder = tmp_path / 'piles/pile_0001'
    folder.mkdir(parents=True)
    (folder / 'pile.json').write_text(json.dumps(dict(
        catalog_id=catalog, plan=[dict(part_id='slab'), dict(part_id='brick')],
        final_poses_xyzwxyz=[[0., 0., REST, *FLAT], [.05, .03, REST, math.cos(.4), 0., 0., math.sin(.4)]])))
    pile = load_pile(folder)
    scene = planner.place_scene(pile.part_bytes, pile.poses, [], 0, .9, .2, .3)
    plan = planner.plan(arm, scene, 'grasp', 0, np.random.default_rng(0))
    timing = {}
    monkeypatch.setattr(demo_recorder, 'SETTLE_LIMIT', 0.)
    slow, _, report = demo_recorder.record(arm, pile, scene, 'grasp', 0, plan, {}, timing)
    assert not slow['success'] and 'too slow' in report['failure'] and timing['ticks'] == 1
    monkeypatch.undo()
    doc, channels, report = demo_recorder.record(arm, pile, scene, 'grasp', 0, plan, {}, timing)
    assert timing['ticks'] == len(channels['tick_phase']) and timing['physics_s'] > 0 and 'timing' not in doc
    assert doc['success'], report
    saved = load_trajectory(save_trajectory(tmp_path / 'trajectories', doc, channels), robots=ROBOT.parent).validate()
    assert saved.doc['engine']['native_sha256'] == demo_recorder.ENGINE_SHA256
    assert saved.doc['engine']['settings'] == demo_recorder.ENGINE_SETTINGS
    success, again, error = demo_recorder.replay(arm, saved)
    assert success and error == 0. and again == report

    from so101.policy_trial import PolicyTrial, RecordedPlayer
    trial, player, going = PolicyTrial(arm, saved), RecordedPlayer(saved), True
    while going:  # Closed loop, with the recording's targets at the policy's rate.
        player.observe(**trial.observe())
        going = trial.run(player.targets()[:16])
    assert trial.outcome()['success'], trial.outcome()
    assert 'late_start' not in trial.outcome()

    for late, already in ((dict(phase='close'), False), (dict(phase='lift', offset_s=.2), False), (dict(phase='close', offset_s=-.1, joint_offset=[.01, 0, 0, 0, 0, 0]), False),
                          (dict(phase='hold', offset_s=.5), True)):
        trial, player, going = PolicyTrial(arm, saved, late=late), RecordedPlayer(saved), True
        begun = trial.observe()
        assert len(begun['time_s']) - 1 == list(saved.observation_ticks).index(trial.late['tick'])  # All of the past, as history.
        if 'joint_offset' in late:
            assert .002 < begun['joints'][-1, 0] - saved['joint_positions_rad'][len(begun['joints']) - 1, 0] < .012
        else:
            np.testing.assert_array_equal(begun['joints'], saved['joint_positions_rad'][:len(begun['joints'])])
        player.observe(**begun)
        while going:
            going = trial.run(player.targets()[:16])
            player.observe(**trial.observe())
        result = trial.outcome()
        assert result['success'] and result['late_start']['achieved_at_start'] == already, result
        assert ('drift_mm' in result['measured']) == (late['phase'] in ('lift', 'hold'))
        if already:  # Doing nothing is enough here: the measuring window opens at the handover.
            trial = PolicyTrial(arm, saved, late=late)
            still = trial.observe()['previous_applied'][-1]
            while trial.run(np.tile(still, (16, 1))):
                pass
            result = trial.outcome()
            assert result['success'] and result['late_start']['lift_at_handover_mm'] > 10, result
    other = saved['tick_joint_velocities_rad_s'].copy()
    other[trial.late['tick']] += 1e-12
    monkeypatch.setitem(saved._decoded, 'tick_joint_velocities_rad_s', other)
    with pytest.raises(RuntimeError, match='does not reproduce'):
        PolicyTrial(arm, saved, late=late)
    monkeypatch.undo()

    world = demo_recorder.build_world(arm.robot, pile.part_bytes, saved['body_poses_xyz_wxyz'][0], saved.static_boxes)
    ticks = {int(tick): i for i, tick in enumerate(saved.observation_ticks)}
    for tick, joints in enumerate(saved['tick_joint_positions_rad']):
        np.testing.assert_array_equal(world.joints(), joints)
        if tick in ticks:
            np.testing.assert_array_equal(world.poses(), saved['body_poses_xyz_wxyz'][ticks[tick]])
        if tick < len(saved['applied_joint_targets_rad']):
            world.control(saved['applied_joint_targets_rad'][tick].tolist())
            world.step(1)
