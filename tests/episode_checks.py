"""Episodes from a saved late start, checked against uninterrupted runs of the same recording."""
import numpy as np
import pytest

pytest.importorskip('scipy')
from recorder_checks import BRICK, FLAT, REST, ROBOT, SLAB, arm  # noqa: F401
from so101 import arm_planner as planner
from so101.pile_catalog import digest, publish_catalog
from so101.pile_state import load_pile
from so101.policy_trial import PolicyTrial, RecordedPlayer
from so101.trajectory_data import load_trajectory, save_trajectory

LATE = dict(grasp=dict(phase='close'), place=dict(phase='place'), push=dict(phase='push'), view=dict(phase='view', offset_s=-2.))


@pytest.fixture(scope='module')
def recordings(arm, tmp_path_factory):  # noqa: F811
    import json
    import math
    from so101 import demo_recorder

    root = tmp_path_factory.mktemp('episodes') / 'data'
    catalog, _ = publish_catalog(root / 'catalog/rust-pile-catalogs', {'brick': digest(BRICK), 'slab': digest(SLAB)}, lambda name: dict(brick=BRICK, slab=SLAB)[name])
    (root / 'piles/pile_0001').mkdir(parents=True)
    (root / 'piles/pile_0001/pile.json').write_text(json.dumps(dict(
        catalog_id=catalog, plan=[dict(part_id='slab'), dict(part_id='brick')],
        final_poses_xyzwxyz=[[0., 0., REST, *FLAT], [.05, .03, REST, math.cos(.4), 0., 0., math.sin(.4)]])))
    pile, made = load_pile(root / 'piles/pile_0001'), {}
    for command in LATE:
        if command == 'view':
            pytest.importorskip('mujoco')
        scene = planner.place_scene(pile.part_bytes, pile.poses, [], 0, .4, .2, .3)
        plan = planner.plan(arm, scene, command, 0, np.random.default_rng(2))
        doc, channels, report = demo_recorder.record(arm, pile, scene, command, 0, plan, {})
        assert doc['success'], (command, report)
        made[command] = load_trajectory(save_trajectory(root / 'trajectories', doc, channels), robots=ROBOT.parent)
    return made


def play(trial, saved):
    player, going = RecordedPlayer(saved), True
    while going:
        player.observe(**trial.observe())
        going = trial.run(player.targets()[:16])
    return trial.outcome()


def same(one, other):
    """Equal verdicts. Builds before 0.6.21 continue a saved state with a tiny error, which contact can amplify; later ones are exact."""
    import legophys

    assert (one['success'], one['failure'], one['furthest'], one['late_start']) == (other['success'], other['failure'], other['furthest'], other['late_start'])
    assert one['measured'].keys() == other['measured'].keys() and one['progress'].keys() == other['progress'].keys()
    if tuple(map(int, legophys.__version__.split('.')[:3])) >= (0, 6, 21):
        assert one == other


@pytest.mark.parametrize('command', LATE)
def test_an_episode_from_a_saved_state_ends_like_the_uninterrupted_run(arm, recordings, command):  # noqa: F811
    from so101.episodes import PreparedStart, Slot

    saved = recordings[command]
    whole = play(PolicyTrial(arm, saved, late=LATE[command]), saved)
    assert whole['success'], whole
    start, slot = PreparedStart(arm, saved, LATE[command]), Slot()
    other = PreparedStart(arm, recordings['grasp'], LATE['grasp'])
    first = play(slot.begin(start), saved)
    same(whole, first)
    stopped = slot.begin(start)  # Leaves the world and the counters in the middle of something else.
    stopped.run(np.tile(stopped.observe()['joints'][-1] + .05, (30, 1)))
    slot.begin(other).run(np.tile(saved['joint_positions_rad'][0], (5, 1)))
    again = play(slot.begin(start), saved)
    assert again == first  # From the same state, bit for bit.


def test_the_camera_check_in_its_own_process_sees_the_same(arm, recordings):  # noqa: F811
    saved = recordings['view']
    scene = planner.Scene(saved.pile.part_bytes, saved['body_poses_xyz_wxyz'][0], saved.static_boxes)
    inside, aside = planner.WristView(arm, scene), planner.WristViewAside(arm, scene)
    assert planner.camera_fovy(arm) == inside.model.cam_fovy[inside.camera]
    shots = [(saved['joint_positions_rad'][i], saved['body_poses_xyz_wxyz'][i]) for i in (-1, -10)]
    assert aside.fewest_pixels(shots, 0) == inside.fewest_pixels(shots, 0) > 0
    with pytest.raises(RuntimeError, match='own process'):
        aside.fewest_pixels(shots, 99)


def test_a_start_from_another_engine_build_must_still_succeed(arm, recordings, monkeypatch):  # noqa: F811
    """The process keeps its one build; here the recording claims to come from an older one."""
    from so101 import demo_recorder
    from so101.episodes import NotReproduced, PreparedStart, Slot

    saved, build = recordings['grasp'], dict(native_sha256=demo_recorder.ENGINE_SHA256, settings=demo_recorder.ENGINE_SETTINGS)
    monkeypatch.setitem(saved.doc, 'engine', dict(saved.doc['engine'], native_sha256='0' * 64))
    start = PreparedStart(arm, saved, LATE['grasp'], build=build)
    assert not start.trial.own_build and play(Slot().begin(start), saved)['success']
    PreparedStart(arm, saved, dict(LATE['grasp'], joint_offset=[.01, 0, 0, 0, 0, 0]), build=build)
    other = saved['requested_joint_targets_rad'].copy()
    other[start.late['tick']:, 5] = arm.opened  # The recorded targets no longer close the hand.
    monkeypatch.setitem(saved._decoded, 'requested_joint_targets_rad', other)
    for late in (LATE['grasp'], dict(LATE['grasp'], joint_offset=[.01, 0, 0, 0, 0, 0])):
        with pytest.raises(NotReproduced):
            PreparedStart(arm, saved, late, build=build)


def test_a_start_whose_outcome_already_holds_is_refused(arm, recordings):  # noqa: F811
    from so101.episodes import AlreadyAchieved, PreparedStart

    late = dict(phase='hold', offset_s=.3)
    with pytest.raises(AlreadyAchieved):
        PreparedStart(arm, recordings['grasp'], late)
    assert PreparedStart(arm, recordings['grasp'], late, allow_achieved=True).late['achieved_at_start']


def test_a_limited_order_changes_nothing_in_free_motion_and_starts_only_with_the_episode(arm, recordings):  # noqa: F811
    from so101.episodes import PreparedStart, Slot

    saved = recordings['view']
    free, wide = (PreparedStart(arm, saved, LATE['view'], lead_limit_deg=limit) for limit in (None, [90.] * 5))
    assert play(Slot().begin(free), saved) == play(Slot().begin(wide), saved)
    tight = PreparedStart(arm, saved, LATE['view'], lead_limit_deg=[.5] * 5)  # The recording itself is still judged, and brought here, without the limit.
    np.testing.assert_array_equal(tight.trial.demo.recorder.applied, free.trial.demo.recorder.applied)
    trial = Slot().begin(tight)
    before = len(trial.demo.recorder.applied)
    trial.run(np.tile(trial.observe()['joints'][-1] + [.5, .5, .5, .5, .5, 0.], (8, 1)))
    q, applied = np.asarray(trial.demo.recorder.q), np.asarray(trial.demo.recorder.applied)
    assert np.abs(applied[before:, :5] - q[before:len(applied), :5]).max() <= np.radians(.5) + 1e-9
