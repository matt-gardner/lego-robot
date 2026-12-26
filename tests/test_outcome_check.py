"""The publisher's own judgement of each command, from saved motion, and removing recordings from the view."""
import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from lego_data_fixture import lego_data  # noqa: F401
from so101 import outcome_check
from so101.control_model.rolling_native_admission import identity
from so101.control_model.rolling_resident import RollingResident, Snapshot, digest
from so101.outcome_check import problem
from so101.sft_view import SftView, add_new, publish

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from correct_sft_view import remove

BRICK = json.dumps(dict(shapes=[dict(kind='box', half_extents_m=[.016, .008, .005], pose=dict(xyz=[0, 0, 0], quat=[1, 0, 0, 0]))])).encode()
DATA = Path(os.environ.get('LEGO_DATA_ROOT', '/no-lego-data')) / 'data/trajectories'
BAD = {  # Real recordings marked as successes: four and two of the new recorder, then the originals of the validation set.
    'pile_0821/traj_da13e0c898bf2d9afbad': 'relative to the gripper', 'pile_0135/traj_56c1753c48b7b2bd6eea': 'above its start',
    'pile_0898/traj_abca707df94c6a9b5b48': 'above its start', 'pile_0372/traj_8150fcd07707113be9b9': 'above its start',
    'pile_1093/traj_2c47f3e816433b75a399': 'above its start', 'pile_0042/traj_d2b444ce30c93cfb1cf5': 'above its start',
    'pile_1200/traj_9db21c2b621e78c4c296': 'above its start', 'pile_1159/traj_23ea85a4d3cb2e7f6215': 'above its start',
    'pile_1163/traj_9ca8dc72802c95023838': 'above its start', 'pile_1033/traj_0e0376df763c0add0663': 'above its start',
    'pile_1203/traj_b5380560686c850c65d3': 'above its start', 'pile_1026/traj_2b092a2abc6ba0b54df2': 'from the goal',
    'pile_1041/traj_f4aa3aaf73163a566d88': 'from the goal', 'pile_1031/traj_01302e5b5792f64d5ac2': 'from the goal',
    'pile_1036/traj_c50c63cfa7b89d8f56f0': 'from the goal', 'pile_1055/traj_209199bb57acafcd868c': 'from the goal'}


def recording(command, phases, gripper, piece, goal=None, others=()):
    """One frame per phase name; positions are ``[x, y, z]`` and nothing turns. ``others`` are bricks that lie still."""
    poses = lambda at: np.c_[np.asarray(at, float), np.tile([1., 0, 0, 0], (len(at), 1))]
    arm = np.zeros((len(phases), 6, 7))
    arm[:, outcome_check.GRIPPER] = poses(gripper)
    bodies = np.stack([poses(piece), *(poses([at] * len(phases)) for at in others)], 1)
    channels = dict(tick_phase=np.array(phases), arm_poses_xyz_wxyz=arm, body_poses_xyz_wxyz=bodies)

    class Recording(dict):
        doc = dict(success=True)
        command = {}
        static_boxes = []
        observation_ticks = np.arange(len(phases))
        pile = SimpleNamespace(part_bytes=[BRICK] * bodies.shape[1])
    made = Recording(channels)
    made.command = dict(phrase=command, target_index=0, goal_xy=goal)
    return made


GRASP = ['approach', 'close', 'lift', 'hold']
HAND = [[.2, 0, .1], [.2, 0, .05], [.2, 0, .1], [.2, 0, .1]]


def test_a_held_piece_rises_with_the_gripper():
    assert problem(recording('grasp', GRASP, HAND, [[.2, 0, .01], [.2, 0, .01], [.2, 0, .06], [.2, 0, .06]])) == ''
    assert '0 mm above its start' in problem(recording('grasp', GRASP, HAND, [[.2, 0, .01]] * 4))
    # Pushed up a little by another piece while the gripper leaves with that one.
    assert '38 mm relative to the gripper' in problem(recording('grasp', GRASP, HAND, [[.2, 0, .01], [.2, 0, .01], [.2, 0, .022], [.2, 0, .022]]))
    # Picked up, then dropped before the hold.
    assert 'above its start' in problem(recording('grasp', GRASP, HAND, [[.2, 0, .01], [.2, 0, .01], [.2, 0, .06], [.2, 0, .01]]))
    assert problem(recording('grasp', GRASP[:2], HAND[:2], [[.2, 0, .01]] * 2)) == 'no lift phase'


def test_a_place_is_judged_by_the_middle_of_the_piece_and_must_come_alone():
    off = json.loads(BRICK)
    off['shapes'][0]['pose']['xyz'] = [.012, 0, 0]
    made = recording('place', ['approach', 'close', 'lift', 'rest'], HAND, [[.2, 0, .01], [.2, 0, .01], [.2, 0, .06], [.2, .1, .01]], goal=[.212, .1])
    assert '12.0 mm from the goal' in problem(made)
    made.pile.part_bytes = [json.dumps(off).encode()]
    assert problem(made) == ''

    steps = np.linspace(0, .1, 21)
    phases = ['close', *['lift'] * 21, 'rest']
    hand = [[.2, 0, .06], *([.2, y, .1] for y in steps), [.2, .1, .1]]
    piece = [[.2, 0, .02], *([.2, y, .06] for y in steps), [.2, .1, .02]]
    alone = recording('place', phases, hand, piece, goal=[.2, .1], others=[[.3, 0, .01]])
    assert problem(alone) == ''
    alone['body_poses_xyz_wxyz'][:, 1, :3] = np.asarray(piece) + [.03, 0, 0]
    assert 'another piece was carried along' in problem(alone)


def test_a_placed_or_pushed_piece_ends_at_its_goal():
    place = lambda end: recording('place', ['approach', 'close', 'lift', 'rest'], HAND, [[.2, 0, .01], [.2, 0, .01], [.2, 0, .06], [*end, .01]], goal=[.2, .1])
    assert problem(place([.2, .109])) == '' and '11.0 mm from the goal' in problem(place([.2, .111]))
    push = lambda end, *others: recording('push', ['push', 'rest'], HAND[:2], [[.2, 0, .01], [*end, .01]], goal=[.23, 0], others=others or [[.2, .2, .01]])
    assert problem(push([.223, 0])) == '' and '9.0 mm from the goal' in problem(push([.221, 0]))
    # Bricks are 32 by 16 mm: this one's long side is 25 or 15 mm from the goal outline, or it lies on the target.
    assert problem(push([.23, 0], [.23, .041, .01])) == '' and '15.0 mm from another piece' in problem(push([.23, 0], [.23, .031, .01]))
    assert problem(push([.23, 0], [.2, 0, .02])) == '1 other piece lay on the pushed piece at the start'
    near = recording('push', ['push', 'rest'], HAND[:2], [[.2, 0, .01], [.205, 0, .01]], goal=[.206, 0])
    assert 'moved only 5.0 mm' in problem(near)


@pytest.mark.skipif(not DATA.is_dir(), reason='needs the recordings')
def test_known_false_successes_are_refused():
    from so101.trajectory_data import load_trajectory
    for name, why in BAD.items():
        assert why in problem(load_trajectory(DATA / name)), name


def test_removed_recordings_stay_out_and_their_validation_piles_stay_reserved(lego_data, monkeypatch):
    for i, pile in enumerate(('pile_0001', 'pile_0001', 'pile_0002', 'pile_0003')):
        lego_data.recording(f'r{i}', pile=pile, scale=.001 * (i + 1), frames=700)
    view, _ = lego_data.view(held=['r2', 'r3'])
    trajectories = lego_data.root / 'trajectories'
    report = SftView(view.root).report
    del report['successful_episodes']
    with pytest.raises(ValueError, match='not in the view'):
        remove(report, trajectories, ['pile_0001/traj_none'])
    with pytest.raises(ValueError, match='would add'):
        remove(report, trajectories, ['pile_0001/traj_r0'])
    report = SftView(view.root).report
    del report['successful_episodes']
    monkeypatch.setattr(outcome_check, 'problem', lambda _: 'left behind')
    counts = remove(report, trajectories, ['pile_0001/traj_r0', 'pile_0002/traj_r2'])
    assert counts == {('training', 'grasp'): 1, ('validation', 'grasp'): 1}
    after = publish(view.root.parents[1], report)
    assert set(after.report['recordings']) == {'r1', 'r3'}
    lego_data.recording('later', pile='pile_0002', scale=.01)
    report = SftView(after.root).report
    skipped = add_new(report, trajectories, failed={'r0': 'outcome check failed: left behind'})
    assert skipped == {'r0': 'outcome check failed: left behind', 'r2': 'independent evaluation family', 'later': 'independent evaluation family'}


def test_a_stopped_run_continues_on_a_corrected_view(lego_data):
    from stage_rolling_continuation import change_evaluation
    for i in range(4):
        lego_data.recording(f'r{i}', pile=f'pile_{i:04d}', scale=.001 * (i + 1), frames=2500)
    view, _ = lego_data.view(held=['r3'])
    old = Snapshot(lego_data.root / 'sft')
    sampler = RollingResident(old)
    try:
        sampler.take()
        plan = sampler.commit(1)
    finally:
        sampler.close()
    report = SftView(view.root).report
    del report['successful_episodes']
    report['recordings']['r0']  # Reserved by the plan, removed below.
    report['segments'] = {k: v for k, v in report['segments'].items() if 'traj_r0' not in k}
    report['train_segments'] = [k for k in report['train_segments'] if 'traj_r0' not in k]
    del report['recordings']['r0']
    report['reserved_entries'].append(dict(pile_sha256='0' * 64, prefix_sha256=None, recording_sha256=None, seed=None))
    publish(old.store, report)
    new = Snapshot(old.store)
    # A saved run keeps its statistics in single precision; the view has all digits.
    single = {k: np.asarray(v, np.float32).tolist() for k, v in view.report['normalization'].items()}
    state = dict(step=1, log=dict(dataset=dict(normalization=single), ready_checkpoint_plan=plan,
                                  run_config=dict(dense_data_identity=identity(view), validation_sources=list(view.report['validation_segments']))))
    change_evaluation(state, new.view)
    plan = state['log']['ready_checkpoint_plan']
    assert plan['step'] == 1 and plan['epoch'] == 1 and state['log']['run_config']['dense_data_identity'] == identity(new.view)
    sampler = RollingResident(new, plan)
    try:
        assert all('traj_r0' not in new.data[k][2] for k in sampler.expected)
        sampler.take()
        assert sampler.commit(2)['step'] == 2
    finally:
        sampler.close()
    # The same held-out recordings and scaling, only others to train on: the series of scores goes on.
    from stage_rolling_continuation import change_recordings
    change_recordings(state, new.view)
    assert state['log']['recording_changes'][-1]['after'] == new.view.revision and len(state['log']['evaluation_changes']) == 1
    assert state['log']['ready_checkpoint_plan']['epoch'] == 2
    other = copy.deepcopy(state)
    other['log']['run_config']['dense_data_identity'] = dict(identity(new.view), held_sha256='0' * 64)
    with pytest.raises(ValueError, match='new evaluation'):
        change_recordings(other, new.view)
    state['log']['dataset']['normalization'] = {}
    with pytest.raises(ValueError, match='another normalization'):
        change_evaluation(state, new.view)
    assert digest({k: v for k, v in plan.items() if k != 'sha256'}) == plan['sha256']
