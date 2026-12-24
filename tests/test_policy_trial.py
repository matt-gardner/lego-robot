"""Closed-loop trials: measured by the recorder's checks, driven at 30 targets a second, fed the training inputs."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('scipy')

from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.exchange import receive, send
from so101.policy_trial import PolicyTrial, next_frame_tick, start_tick
from lego_data_fixture import lego_data  # noqa: F401
from recorder_checks import FLAT, REST, SLAB

LIMITS = np.array([[-2., 2.]] * 6)


class FakeWorld:
    """The piece moves as ``script(tick)`` says: its position and the arm links touching it."""

    def __init__(self, script):
        self.script, self.ticks, self.q, self.grounded = script, 0, [0.] * 6, False

    def joints(self):
        return list(self.q)

    def joint_velocities(self):
        return [0.] * 6

    def poses(self):
        return [[*self.script(self.ticks)[0], *FLAT]]

    def arm_poses(self):
        return [[0., 0., 0., *FLAT]] * 6

    def configure_impulse_ledger(self):
        pass

    def impulse_ledger(self, body_id):
        position, links = self.script(self.ticks)
        others = [dict(kind='arm', link_id=link) for link in links] + [dict(kind='static')] * (self.grounded or position[2] <= REST)
        up = [0., 0., 1. / max(1, len(others))]
        pairs = [dict(a=other, b=dict(kind='pile', body_id=body_id), impulse_on_b_world_ns=up, normal_impulse_on_b_world_ns=up) for other in others]
        return dict(last_native_interval=dict(pairs=pairs, gravity=[dict(body_id=body_id, impulse_world_ns=[0., 0., -1.])]))

    def current_arm_contacts(self):
        return [(link, 1) for link in self.script(self.ticks)[1]]

    def arm_gravity_torque(self, request):
        return [0.] * 6, 1.

    def control(self, target):
        self.q = list(target)

    def step(self, count):
        self.ticks += count


def trial(command, script, goal=None, limit_s=6.):
    world = FakeWorld(script)
    demo = object.__new__(demo_recorder.Demonstration)
    demo.world, demo.target, demo.command, demo.plan, demo.arm = world, 0, command, dict(goal=goal), None
    demo.recorder, demo.start, demo.cloud = demo_recorder.Recorder(world, 0, command), np.array(world.poses()[0]), planner.surface_points(SLAB)
    demo.camera_overlap = lambda: 3.
    made = object.__new__(PolicyTrial)
    made.command, made.goal = command, goal
    made.start(demo, LIMITS)
    made.begin(limit_s)
    return made


def play(made, target=np.zeros(6)):
    while made.run(np.tile(target, (16, 1))):
        pass
    return made.outcome()


def at(*points):
    """(from tick, position, touching links) steps."""
    return lambda tick: next((p, links) for start, p, links in reversed(points) if tick >= start)


START, UP = [.2, 0., REST], [.2, 0., REST + .05]


def test_a_grasp_counts_once_the_piece_stayed_up_long_enough():
    held = play(trial('grasp', at((0, START, ()), (300, UP, (4, 5)))))
    assert held['success'] and held['furthest'] == 'succeeded' and held['progress']['simulated_s'] < 300 * .002 + 1.4 + .1
    dropped = play(trial('grasp', at((0, START, ()), (300, UP, (4, 5)), (900, START, ()))))
    assert not dropped['success'] and dropped['failure'] == 'time limit' and dropped['furthest'] == 'lifted the piece'
    again = play(trial('grasp', at((0, START, ()), (300, UP, (4, 5)), (900, START, ()), (1200, UP, (4, 5)))))
    assert again['success']
    assert play(trial('grasp', at((0, START, ()))))['furthest'] == 'never touched the piece'


def test_a_grasp_recording_succeeds_once_its_piece_was_held_up_not_at_its_end():
    from types import SimpleNamespace
    from so101.policy_trial import recorded_success_tick

    class Saved(dict):
        observation_ticks = np.array([next_frame_tick(i) for i in range(240)])
        command = dict(phrase='grasp', target_index=1)

    height = np.zeros(240)
    height[60:80], height[100:] = .02, np.linspace(.0101, .05, 140)  # First dropped again, then raised for good.
    poses = np.zeros((240, 2, 7))
    poses[:, 1, 2] = .3 + height
    saved = Saved(body_poses_xyz_wxyz=poses)
    assert recorded_success_tick(saved) == next_frame_tick(142)  # 1.4 s are 42 frames.
    poses[120:, 1, 2] = .3
    with pytest.raises(ValueError, match='never holds'):
        recorded_success_tick(saved)
    saved.command = dict(phrase='push', target_index=1)
    with pytest.raises(ValueError, match='grasps'):
        recorded_success_tick(saved)


def test_a_placed_piece_must_have_been_lifted_and_be_let_go():
    goal, there = [.23, 0.], [.23, 0., REST]
    path = ((0, START, ()), (200, UP, (4, 5)), (600, there, (4, 5)))
    assert play(trial('place', at(*path, (800, there, ())), goal))['success']
    assert not play(trial('place', at(*path), goal))['success']  # Still in the hand.
    slid = play(trial('place', at((0, START, ()), (600, there, ())), goal))
    assert not slid['success'] and slid['progress']['best_goal_error_mm'] == pytest.approx(0.)
    far = play(trial('place', at(*path[:2], (600, [.25, 0., REST], ())), goal))
    assert not far['success'] and far['progress']['final_goal_error_mm'] == pytest.approx(20.)


def test_an_outcome_reached_just_before_the_limit_may_finish_and_tipping_is_not_lifting():
    late = trial('grasp', at((0, START, ()), (900, UP, (4, 5))), limit_s=2.)
    assert play(late)['success'] and late.outcome()['progress']['simulated_s'] > 3.
    goal, there = [.23, 0.], [.23, 0., REST]
    tipped = trial('place', at((0, START, ()), (200, UP, (4, 5)), (600, there, ())), goal)
    tipped.demo.world.grounded = True  # On the table all along.
    assert not play(tipped)['success'] and tipped.outcome()['progress']['most_lift_mm'] == 0


def test_a_push_must_reach_the_goal_and_a_pinch_ends_it(monkeypatch):
    goal = [.23, 0.]
    assert play(trial('push', at((0, START, ()), (300, [.225, 0., REST], ())), goal))['success']
    short = play(trial('push', at((0, START, ()), (300, [.215, 0., REST], ())), goal))
    assert not short['success'] and short['progress']['moved_mm'] == pytest.approx(15.)
    pinched = trial('push', at((0, START, ()), (300, [.225, 0., REST], ())), goal)
    pinched.demo.recorder.pinched = 1
    assert play(pinched)['failure'].startswith('pinched')


def test_a_view_must_last_and_must_not_touch(monkeypatch):
    centred = {'now': True}
    monkeypatch.setattr(planner, 'image_position', lambda *_: (.5, .5 if centred['now'] else .9, .1))

    def view(script):
        made = trial('view', script)
        made.demo.arm = SimpleNamespace(site=lambda *_: None)
        made.demo.plan.update(fovy=50., wrist=SimpleNamespace(fewest_pixels=lambda *_: planner.VIEW_PIXELS))
        return made

    seen = play(view(at((0, START, ()))))
    assert seen['success'] and seen['progress']['simulated_s'] < 1.2
    assert play(view(at((0, START, ()), (100, START, (4,)))))['failure'] == 'touched a piece'
    made = view(at((0, START, ())))
    made.run(np.zeros((10, 6)))
    centred['now'] = False  # A look away starts the second over.
    made.run(np.zeros((3, 6)))
    centred['now'] = True
    assert play(made)['progress']['simulated_s'] > 1.4


def test_a_late_start_is_named_by_phase_and_falls_on_a_camera_frame():
    phases = np.repeat(['settle', 'approach', 'push', 'approach', 'push', 'rest'], 250)
    saved = SimpleNamespace(observation_ticks=np.array([next_frame_tick(i) for i in range(91)]))
    saved = type('Saved', (), dict(observation_ticks=saved.observation_ticks, __getitem__=lambda self, name: phases))()
    assert abs(start_tick(saved, 'push') - 500) <= 9 and abs(start_tick(saved, 'push', occurrence=-1) - 1000) <= 9
    assert abs(start_tick(saved, 'rest', -.3) - 1100) <= 9 and start_tick(saved, 'rest', -.3) in saved.observation_ticks
    with pytest.raises(ValueError, match='its phases are'):
        start_tick(saved, 'close')
    with pytest.raises(ValueError, match='outside'):
        start_tick(saved, 'rest', 2.)


def test_what_the_recording_did_before_a_late_start_counts_toward_the_outcome():
    goal, there = [.23, 0.], [.23, 0., REST]
    made = trial('place', at((0, UP, (4, 5)), (300, there, ())), goal)  # Already in the hand when the policy begins.
    made.demo.start = np.array([*START, *FLAT])
    assert play(made)['success']
    lowered = trial('place', at((0, [.23, 0., REST + .004], (4, 5)), (300, there, ())), goal)
    assert not play(lowered)['success']
    lowered = trial('place', at((0, [.23, 0., REST + .004], (4, 5)), (300, there, ())), goal)
    lowered.late = dict(first=lowered.demo.centre(), most_lift=.05, tick=0)
    lowered.begin(6.)
    result = play(lowered)
    assert result['success'] and result['late_start'] == dict(most_lift_before_mm=50., tick=0, achieved_at_start=False, lift_at_handover_mm=0.)
    pushed = trial('push', at((0, [.227, 0., REST], ()), (300, [.23, 0., REST], ())), goal)
    assert not play(pushed)['success']  # Three millimetres are not a push.
    pushed = trial('push', at((0, [.227, 0., REST], ()), (300, [.23, 0., REST], ())), goal)
    pushed.late = dict(first=np.array([.2, 0., REST]), most_lift=0., tick=0)
    pushed.begin(6.)
    assert play(pushed)['success']


def test_targets_are_joined_as_in_a_replay_at_the_policys_rate():
    made = trial('grasp', at((0, START, ())), limit_s=60.)
    path = np.cumsum(np.random.default_rng(0).normal(size=(31, 6)) * .02, 0)
    for low in (0, 15):
        made.run(path[low:low + 16])
    ticks = np.array([next_frame_tick(i) for i in range(31)])
    assert ticks.tolist() == [round(o[0] / demo_recorder.DT) for o in made.demo.recorder.observations]
    want = np.stack([np.interp(np.arange(ticks[-1]), ticks, column) for column in path.T], 1)
    np.testing.assert_allclose(np.array(made.demo.recorder.requested), want, atol=1e-12)
    seen = made.observe()
    assert len(seen['time_s']) == 31 and np.isnan(seen['previous_applied'][0]).all()
    np.testing.assert_allclose(seen['previous_applied'][1:], want[ticks[1:] - 1], atol=1e-12)
    assert len(made.demo.recorder.observations) == 31 and made.sent == 31


def test_targets_outside_the_joint_range_are_held_at_its_edge_and_counted():
    made = trial('grasp', at((0, START, ())))
    made.run(np.full((3, 6), 9.))
    assert np.max(made.demo.recorder.requested) == 2. and made.outcome()['progress']['clipped_targets'] == 3
    with pytest.raises(ValueError):
        made.run(np.full((3, 6), np.nan))


def test_several_servers_share_one_queue_and_an_error_ends_only_its_own_trial(tmp_path):
    import threading
    import time

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from run_policy_trials import serve

    def physics(folder, delay, seen):
        time.sleep(delay)
        send(folder, 'ready')
        while True:
            info, _ = receive(folder, 'start', timeout=20)
            if info.get('finish'):
                return
            for step in range(3):
                send(folder, f'seen-{step}', joints=np.full((1, 6), float(step)))
                _, arrays = receive(folder, f'targets-{step}', timeout=20)
                seen.append((info['trajectory'], step, float(arrays['targets'][0, 0])))
            send(folder, 'result', dict(error='too slow') if info['trajectory'].endswith('2') else dict(success=True))

    def run(count):
        folders, seen, rows = [tmp_path / f'{count}-{i}' for i in range(count)], [], []
        for folder in folders:
            folder.mkdir()
        threads = [threading.Thread(target=physics, args=(folder, .2 * i, seen)) for i, folder in enumerate(folders)]
        for thread in threads:
            thread.start()

        def player(trajectory):
            total = [float(trajectory.doc['trajectory_id'])]
            return SimpleNamespace(observe=lambda joints: total.append(joints[0, 0]), targets=lambda: np.full((2, 6), sum(total)))

        queue = [(str(i), SimpleNamespace(doc=dict(pile_id='pile', trajectory_id=str(i)))) for i in range(7)]
        serve(queue, folders, player, lambda trial, info, arrays: rows.append((trial['ident'], trial['step'], info)), silence=20)
        for thread in threads:
            thread.join(5)
            assert not thread.is_alive()
        # A server that appears after the queue is empty leaves its greeting unread and still finds the end.
        assert {path.name for folder in folders for path in folder.iterdir()} <= {'ready.npz'}
        return sorted(seen), sorted(rows, key=lambda row: row[0])

    alone, several = run(1), run(3)
    assert alone == several and len(alone[1]) == 7 and [row[2].get('error') for row in alone[1]].count('too slow') == 1
    late = tmp_path / 'late'
    late.mkdir()
    with pytest.raises(TimeoutError):
        serve([('a', None)], [late], None, None, silence=.05)
    assert (late / 'STOP').exists()


def test_late_starts_multiply_the_recordings_and_reach_the_server(tmp_path):
    import threading

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from run_policy_trials import at_starts, late_start, listed_starts, serve
    from so101.policy_trial import StillPlayer

    made = [(name, SimpleNamespace(command=dict(phrase=command), doc=dict(pile_id='pile', trajectory_id=name))) for name, command in (('a', 'grasp'), ('b', 'push'), ('c', 'view'))]
    queue = at_starts(made, [late_start(text) for text in ('grasp:close:-0.3', 'grasp:close:0', 'push:push:0:-1')])
    assert [item[0] for item in queue] == ['a@close-0.3', 'a@close+0', 'b@push+0#-1'] and at_starts(made, None) is made
    assert queue[2][2] == dict(phase='push', offset_s=0., occurrence=-1)
    listed = [dict(recording=name, name='near', late=dict(phase='close', joint_offset=[.01] * 6)) for name in ('b', 'elsewhere')]
    (tmp_path / 'starts.jsonl').write_text('\n'.join(map(json.dumps, listed)))
    assert listed_starts(made, tmp_path / 'starts.jsonl') == [('b@near', made[1][1], listed[0]['late'])]
    with pytest.raises(ValueError):
        late_start('grasp:close')
    asked = []

    def physics():
        send(tmp_path, 'ready')
        while not (info := receive(tmp_path, 'start', timeout=20)[0]).get('finish'):
            asked.append(info.get('late'))
            for step in range(2):  # Held at the target applied before the handover, whatever is measured later.
                send(tmp_path, f'seen-{step}', previous_applied=np.array([[np.nan] * 6, [1. + step] * 6]))
                assert (receive(tmp_path, f'targets-{step}', timeout=20)[1]['targets'] == 1.).all()
            send(tmp_path, 'result', dict(success=False))

    thread = threading.Thread(target=physics)
    thread.start()
    rows = []
    save = lambda trial, *_: rows.append(trial['ident'])
    serve(queue, [tmp_path], lambda _: StillPlayer(), save, silence=20, stay=True)
    assert thread.is_alive()  # The same server answers a second run.
    serve([('plain', made[0][1])], [tmp_path], lambda _: StillPlayer(), save, silence=20)
    thread.join(5)
    assert not thread.is_alive() and asked == [item[2] for item in queue] + [None] and rows[-1] == 'plain'


def test_recordings_for_different_engines_are_not_mixed():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from run_policy_trials import different_engines

    def made(ident, build, **settings):
        return ident, SimpleNamespace(doc=dict(engine=dict(native_sha256=build * 64, settings=settings)))

    assert different_engines([]) == different_engines([made('a', '1', x='0', y='1'), made('b', '1', y='1', x='0')]) == []
    for other in (made('b', '1', x='1'), made('b', '2', x='0')):
        lines = different_engines([made('a', '1', x='0'), other])
        assert len(lines) == 2 and lines[1].endswith(': b')


def test_messages_arrive_whole_once_and_a_stop_ends_the_wait(tmp_path):
    send(tmp_path, 'seen-0', dict(note='a'), joints=np.arange(6.))
    info, arrays = receive(tmp_path, 'seen-0')
    assert info == dict(note='a') and arrays['joints'].tolist() == list(range(6)) and not list(tmp_path.iterdir())
    with pytest.raises(TimeoutError):
        receive(tmp_path, 'seen-1', timeout=.05)
    (tmp_path / 'STOP').touch()
    with pytest.raises(RuntimeError):
        receive(tmp_path, 'seen-1')


@pytest.mark.parametrize('box_sights', [False, True])
def test_live_inputs_equal_the_training_dataset(lego_data, box_sights):  # noqa: F811
    pytest.importorskip('drjit')
    from so101.control_model.live_policy import LivePolicy
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.sft_view import current
    from so101.trajectory_data import decode_joints, encode_joints, load_trajectory

    class Provider:
        """Labels and pixels that depend on the arm's position in the scene."""

        def prepare(self, source, episode, rows, index, end):
            for row in rows[index:end + 1]:
                n = len(row['command_roles'])
                row.update(amodal_valid=[1.] * n, amodal_features=[(row['state'][0] / 90, .5, .1, 0., 0.)] * n, command_visibility=[1.] * n,
                           amodal_sights=[(row['state'][0] / 90, .5, .1, 0., 0., -.6, .1, .2, .3)] * n,
                           command_depth_m=[.2] * n, command_depth_valid=[1.] * n, command_center_valid=[1.] * n)

        def __call__(self, source, row):
            return np.full((240, 320, 3), int(abs(row['state'][1])) % 256, np.uint8)

    lego_data.recording('a')
    lego_data.view()
    root = lego_data.root / 'sft/revisions' / current(lego_data.root / 'sft')
    data = EntityTrajectoryDataset(root, 50, 4, normalization=None, wrist_rgb_provider=Provider(), current_rgb_only=True, box_sights=box_sights)
    statistics = data.normalization()
    episode, offset = data.samples[5]
    frame = data.episodes[episode][2][offset]['source_frame']
    saved = load_trajectory(data.episodes[episode][1]['dense_recording'])
    np.random.seed(3)
    want = data[5]
    config = SimpleNamespace(history_steps=4, max_entities=4, box_sights=box_sights)
    live = LivePolicy((None, config, statistics), saved, seed=3, provider=Provider())
    ticks = saved.observation_ticks[:frame + 1]
    applied = np.array([saved['applied_joint_targets_rad'][tick - 1] if tick else np.full(6, np.nan) for tick in ticks])
    live.observe(saved['joint_positions_rad'][:frame + 1], saved['arm_poses_xyz_wxyz'][:frame + 1], saved['body_poses_xyz_wxyz'][:frame + 1], applied)
    got = live.sample()
    for key in ('images', 'history_state', 'history_action', 'entity_box', 'entity_box_valid', 'entity_visibility', 'entity_mask'):
        np.testing.assert_array_equal(want[key].numpy(), got[key].numpy(), err_msg=key)
    assert want['task'] == got['task'] and want['roles'] == got['roles']
    joints = saved['joint_positions_rad'][:5]
    np.testing.assert_allclose(decode_joints(encode_joints(joints, saved.joint_limits), saved.joint_limits), joints, atol=1e-6)



class StuckWorld(FakeWorld):
    """Something is in the arm's way: it never moves, whatever it is told."""

    def __init__(self):
        super().__init__(lambda tick: ([0., 0., REST], []))

    def arm_gravity_torque(self, request):
        return [.05] * 6, 1.

    def control(self, target):
        self.told = list(target)


def test_the_order_does_not_run_away_from_a_stuck_arm():
    limit, orders = np.radians([9., 7., 6., 9., 28.]), {}
    for name, value in (('free', None), ('limited', limit)):
        recorder = demo_recorder.Recorder(StuckWorld(), 0, 'grasp')
        assert recorder.lead_limit is None  # Off unless asked for.
        recorder.lead_limit = value
        for _ in range(20):  # As a policy does: a little further than the last applied target each time.
            last = recorder.applied[-1] if recorder.applied else np.zeros(6)
            recorder.request = last + .1
            recorder.tick()
        orders[name] = recorder.applied[-1]
        np.testing.assert_array_equal(recorder.world.told, recorder.applied[-1])  # What is logged is what the arm got.
    assert (orders['free'] > 1.9).all()
    np.testing.assert_allclose(orders['limited'][:5], limit)
    assert orders['limited'][5] > 1.9  # The gripper presses as before.
    recorder.request = np.full(6, -.01)
    recorder.tick()
    np.testing.assert_allclose(recorder.applied[-1][:5], .04)  # Back at once, with the lead against gravity.


def test_the_limit_needs_five_positive_numbers():
    from so101.episodes import PreparedStart

    for wrong in ([1, 2, 3], [1, 2, 3, 4, 0], [1, 2, 3, 4, float('nan')]):
        with pytest.raises(ValueError, match='five arm joints'):
            PreparedStart(None, None, {}, lead_limit_deg=wrong)
