import json
import time

import numpy as np
import pytest

from lego_data_fixture import lego_data  # noqa: F401
from so101.control_model.rolling_resident import RollingResident, Snapshot, adopt, digest
from so101.sft_view import SftView, add_new, continuous_ranges, current, starts
from so101.trajectory_data import BOX_GOAL, load_trajectory


def test_starts_need_real_history_and_full_horizon():
    rows = [dict(prior_valid=i != 0) for i in range(60)]
    assert starts(rows) == list(range(4, 10))
    assert starts(rows[:50]) == [] and starts(rows[1:55]) == [3]


def test_view_reports_every_recording_it_leaves_out(lego_data):
    lego_data.recording('good')
    lego_data.recording('failed', success=False)
    lego_data.recording('no-controls', drop=['applied_joint_targets_rad'])
    lego_data.recording('short', frames=40)
    lego_data.recording('held-back', sft_exclusion='withheld by its source')
    view, skipped = lego_data.view()
    assert list(view.report['recordings']) == ['good'] and current(lego_data.root / 'sft') == view.revision
    assert skipped == {'failed': 'not a confirmed success', 'no-controls': 'recorder saved no applied controls',
                       'short': 'no window with full history and horizon', 'held-back': 'withheld by its source'}


def test_new_recording_joins_but_held_out_pile_does_not(lego_data):
    lego_data.recording('held', pile='pile_0002')
    lego_data.recording('train')
    view, _ = lego_data.view(held=['held'])
    lego_data.recording('later')
    lego_data.recording('same-pile-as-held', pile='pile_0002')
    report = SftView(view.root).report
    assert add_new(report, lego_data.root / 'trajectories') == {'same-pile-as-held': 'independent evaluation family'}
    assert set(report['recordings']) == {'held', 'train', 'later'}


def test_removed_wait_splits_ranges(lego_data):
    folder = lego_data.recording('a', frames=200)
    t = load_trajectory(folder)
    q, command = t['joint_positions_rad'].copy(), t['requested_joint_targets_rad'].copy()
    q[80:120] = q[80]
    command[790:1200] = command[790]
    t._decoded.update(joint_positions_rad=q, requested_joint_targets_rad=command)
    first, second = continuous_ranges(t)
    assert first[0] == 0 and 80 <= first[1] <= 85 and 115 <= second[0] <= 120 and second[1] == 199


def test_edited_view_or_recording_is_rejected(lego_data):
    lego_data.recording('a')
    view, _ = lego_data.view()
    key = view.report['train_segments'][0]
    body = (view.root / 'collection.json').read_text()
    (view.root / 'collection.json').write_text(body.replace('"grasp"', '"view"'))
    with pytest.raises(ValueError, match='not a pinned'):
        SftView(view.root)
    (view.root / 'collection.json').write_text(body)
    view.report['segments'][key]['rows_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='rows changed'):
        view.segment(key)


def test_sampler_checkpoint_moves_only_to_the_view_that_replaced_its_dataset(lego_data):
    for i in range(3):
        lego_data.recording(f'r{i}', frames=700, scale=.001)
    lego_data.view()
    snapshot = Snapshot(lego_data.root / 'sft')
    sampler = RollingResident(snapshot)
    try:
        while (batch := sampler.take()) is None:
            raise AssertionError('no batch')
        assert len(set.union(*(snapshot.intervals(k) for k, _ in batch))) == 32 * 50
        plan = sampler.commit(1)
    finally:
        sampler.close()
    old = {k: v for k, v in plan.items() if k != 'sha256'}
    old['pin'] = {'revision': '0' * 64, 'receipt': '1' * 64}
    moved = adopt(dict(old, sha256=digest(old)), snapshot)
    assert moved['pin'] == snapshot.pin and moved['committed'] == plan['committed']
    old['pin'] = {'revision': '2' * 64}
    with pytest.raises(ValueError, match='unrelated'):
        adopt(dict(old, sha256=digest(old)), snapshot)


def test_repeated_motion_is_one_interval(lego_data):
    folder = lego_data.recording('a', frames=120)
    t = load_trajectory(folder)
    from so101.trajectory_data import save_trajectory
    doc = {**json.loads((folder / 'trajectory.json').read_text()), 'trajectory_id': 'traj_b', 'recording_id': 'b', 'recording_sha256': 'b' * 64}
    channels = {k: np.array(t[k]) for k in t}
    channels['phase'][:] = 'other'
    save_trajectory(lego_data.root / 'trajectories', doc, channels)
    lego_data.view()
    s = Snapshot(lego_data.root / 'sft')
    first = t.doc['recording_sha256']
    assert s.intervals(f'{first}:10') == s.intervals('b' * 64 + ':10')


def test_same_motion_with_another_command_is_another_example(lego_data):
    folder = lego_data.recording('a', frames=120)
    t = load_trajectory(folder)
    from so101.trajectory_data import save_trajectory
    doc = {**json.loads((folder / 'trajectory.json').read_text()), 'trajectory_id': 'traj_b', 'recording_id': 'b', 'recording_sha256': 'b' * 64}
    doc['command'] = {**doc['command'], 'phrase': 'place', 'goal_xy': [.2, .01], **BOX_GOAL}
    save_trajectory(lego_data.root / 'trajectories', doc, {k: np.array(t[k]) for k in t})
    lego_data.view()
    s = Snapshot(lego_data.root / 'sft')
    assert not s.intervals(t.doc['recording_sha256'] + ':10') & s.intervals('b' * 64 + ':10')
    sampler = RollingResident(s)
    sampler.close()
    assert {s.data[k][1] for k in sampler.expected} == {t.command['phrase'], 'place'}


def test_a_recording_that_does_not_render_is_named_and_left_out(lego_data):
    from so101.sft_view import add_new
    lego_data.recording('a')
    view, _ = lego_data.view()
    lego_data.recording('good', scale=.001)
    lego_data.recording('bad', scale=.002)
    report = json.loads((view.root / 'collection.json').read_text())
    skipped = add_new(report, lego_data.root / 'trajectories', failed={'bad': 'render failed: ValueError: no'})
    assert skipped == {'bad': 'render failed: ValueError: no'} and 'good' in report['recordings'] and 'bad' not in report['recordings']
    assert report['summary']['excluded'] == {'render failed: ValueError: no': 1}


def test_a_recording_saved_during_the_render_check_waits_for_the_next_run(lego_data, monkeypatch):
    import sys
    from pathlib import Path
    from so101.sft_view import current
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / 'scripts'))
    import publish_sft_view
    lego_data.recording('a')
    lego_data.view()
    lego_data.recording('good', scale=.001)
    lego_data.recording('bad', scale=.002)
    checked = []

    def render(root, names):
        checked.append(names)
        if len(checked) == 1:
            lego_data.recording('late', scale=.003)
            return {'bad': 'ValueError: no'}
        return {}

    def recordings():
        store = lego_data.root / 'sft'
        return set(json.loads((store / 'revisions' / current(store) / 'collection.json').read_text())['recordings'])

    monkeypatch.setattr(publish_sft_view, 'render', render)
    def problem(recording):
        if recording.doc['recording_id'] == 'unreadable':
            raise KeyError('goal_xy')
        return 'left behind' if recording.doc['recording_id'] == 'dropped' else ''

    monkeypatch.setattr('so101.outcome_check.problem', problem)
    lego_data.recording('dropped', scale=.004)
    lego_data.recording('unreadable', scale=.005)
    refused = {'dropped': 'outcome check failed: left behind', 'unreadable': "outcome check could not run: KeyError: 'goal_xy'"}
    before = recordings()
    assert publish_sft_view.update(lego_data.root) == {'bad': 'render failed: ValueError: no', **refused}
    assert recordings() == before | {'good'}
    assert json.loads((lego_data.root / 'sft/render_failures.json').read_text())['failures'] == {'bad': 'render failed: ValueError: no', **refused}
    assert publish_sft_view.update(lego_data.root) == refused
    assert checked == [['bad', 'good'], ['bad', 'late']] and recordings() == before | {'good', 'bad', 'late'}


def test_a_later_view_keeps_finished_windows_and_a_resumed_run_adopts_it(lego_data):
    from so101.sft_view import add_new, publish
    lego_data.recording('a', frames=2500)
    view, _ = lego_data.view()
    old = Snapshot(lego_data.root / 'sft')
    sampler = RollingResident(old)
    try:
        sampler.take()
        plan = sampler.commit(1)
        while not sampler.ready:
            time.sleep(.001)
        finished = dict(sampler.ready)
        lego_data.recording('b', frames=700, scale=.001)
        report = json.loads((view.root / 'collection.json').read_text())
        add_new(report, lego_data.root / 'trajectories')
        waiting = publish(old.store, report, activate=False)
        assert Snapshot(old.store).revision == old.revision != waiting.revision
        publish(old.store, report)
        new = Snapshot(old.store)
        sampler.refresh(new)
        assert finished and finished.items() <= sampler.ready.items() and set(sampler.used) == set(plan['committed'])
        assert any(new.segments[new.data[k][2]][0]['recording_id'] == 'b' for k in sampler.todo)
    finally:
        sampler.close()
    moved = adopt(plan, new)
    assert moved['pin'] == new.pin and moved['committed'] == plan['committed']
