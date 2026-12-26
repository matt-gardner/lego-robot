"""Switches for short training rounds: same gradient in parts, a falling rate, an average, renewed renderers, a share for the newest corrections."""
from collections import Counter
import json
import os
import time

import numpy as np
import pytest
import torch
from test_corrections import correct, main_view
from test_sft_view import lego_data  # noqa: F401

from so101.control_model import dense_render_pool as ipc
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows, publish_corrections
from so101.short_round import RunningAverage, became_worse, falling_rate


def test_the_rate_falls_from_the_first_step_of_the_round_to_its_last():
    rates = [falling_rate(step, 100, 550, 3e-5, 3e-6) for step in range(101, 551)]
    assert rates[0] == pytest.approx(3e-5) and rates[-1] == pytest.approx(3e-6)
    assert all(a > b for a, b in zip(rates, rates[1:])) and rates[225] == pytest.approx(1.65e-5, rel=.02)
    held = [falling_rate(step, 100, 440, 1e-4, 1e-5, .6) for step in range(101, 441)]
    assert set(held[:204]) == {1e-4} and held[-1] == pytest.approx(1e-5) and all(a > b for a, b in zip(held[204:], held[205:]))
    for wrong in ((5, 5, 1e-5, 1e-6), (1, 5, 1e-6, 1e-5), (1, 5, 1e-5, 0.), (1, 5, 1e-5, 1e-6, 1.)):
        with pytest.raises(ValueError):
            falling_rate(3, *wrong)


def test_scores_of_the_average_stay_out_of_the_runs_own_history(tmp_path):
    from types import SimpleNamespace

    from so101.control_model.dense_validation import DenseValidationPanel

    panel = DenseValidationPanel(SimpleNamespace(view=SimpleNamespace(report={'unavailable_validation_only': {}})), None, tmp_path, 0, None)
    panel.history = [dict(step=10, own=True), dict(step=10, own=False)]
    panel.forget_last()
    assert panel.history == [dict(step=10, own=True)]
    assert json.loads((tmp_path / 'validation_history.json').read_text()) == panel.history


def test_an_average_can_pass_where_the_weights_themselves_would_end_the_round():
    def scores(grasp, spread):
        return dict(action_error=dict(arm_degrees=2.8, by_command=dict(grasp=dict(arm_degrees=grasp))), **{'panel steady': dict(steady=dict(spread_deg=[1., spread, 9.]))})

    first = scores(2.17, 6.6)
    assert 'ordinary grasps' in became_worse(first, scores(2.35, 6.6), 1., .12, 1.3)
    assert became_worse(first, scores(2.20, 8.0), 1., .12, 1.3) is None
    assert 'spreads' in became_worse(first, scores(2.20, 8.7), 1., .12, 1.3)


def test_the_average_follows_the_last_steps_and_leaves_the_model_as_it_was():
    model = torch.nn.Linear(2, 1, bias=False)
    frozen = model.register_parameter('frozen', torch.nn.Parameter(torch.ones(1), requires_grad=False)) or model.frozen
    average, values = RunningAverage(model, 20, start=5), []
    for step in range(200):
        values.append(step + 1.)
        with torch.no_grad():
            model.weight.fill_(values[-1])
        average.update()
        if step == 3:
            assert average.mean['weight'][0, 0].item() == pytest.approx(np.mean(values))  # A plain mean at first.
    assert 185 < average.mean['weight'][0, 0].item() < 195
    before = model.weight.detach().clone()
    with average.in_place():
        assert torch.equal(model.weight, average.mean['weight']) and torch.equal(frozen, torch.ones(1))
    assert torch.equal(model.weight, before)
    again = RunningAverage(model, 20, start=5, saved=average.state())  # The round was interrupted.
    assert again.count == 200 and torch.equal(again.mean['weight'], average.mean['weight'])
    assert RunningAverage(model, 20, start=300, saved=average.state()).count == 0  # A new round begins its own.


def grow(conn, catalog, renderer):
    kept = []
    while (message := conn.recv()) is not None:
        ordinal, size = message
        kept.append(np.ones(size, np.uint8))
        conn.send((ordinal, True, dict(telemetry={'pid': os.getpid()})))


def test_a_worker_that_has_grown_is_replaced_between_two_requests(monkeypatch):
    monkeypatch.setattr(ipc, '_worker', grow)
    with ipc.DenseRenderPool(nslots=2, catalog=None, reserve_bytes=0, restart_bytes=400 * 2 ** 20) as pool:
        first = [p.pid for p in pool.procs]
        pids = []
        for ordinal in range(3):
            pool.submit(0, ordinal, 300 * 2 ** 20)
            pids.append(pool.result(0, ordinal)['telemetry']['pid'])
        pool.submit(1, 9, 1)
        assert pool.result(1, 9)['telemetry']['pid'] == first[1]
        time.sleep(.6)  # The watch goes on with the new one.
        assert pool.restarts >= 1 and pids[0] == first[0] != pids[-1] and pool.watch.error is None
        assert {p.pid for p in pool.watch.procs[1:]} == {p.pid for p in pool.procs}


def newest(lego_data, share):  # noqa: F811
    old = [correct(lego_data, f'o{i}', f'o{i}', 2) for i in range(6)]
    for i in range(2):
        correct(lego_data, f'n{i}', f'n{i}', 2)
    place = dict(phrase='place', target_index=1, goal_xy=[.2, 0.], goal_point='resting box centre')
    for i in range(3):  # Only the older ones have places.
        correct(lego_data, f'p{i}', f'p{i}', 2, command=place)
    names = {f'{old[0].parent.name}/traj_n{i}' for i in range(2)}
    publish_corrections(lego_data.root / 'corrections/first', main_view(lego_data), newest=names)
    snapshot = Snapshot(lego_data.root / 'corrections/first/sft')
    return snapshot, CorrectionWindows(snapshot, seed=1, newest=share)


def test_the_newest_get_their_share_and_the_commands_keep_theirs(lego_data, monkeypatch):  # noqa: F811
    monkeypatch.setattr('so101.corrections.moment_near_goal', lambda trajectory: None)
    snapshot, windows = newest(lego_data, .5)
    entries, count, commands = snapshot.view.report['corrections'], Counter(), Counter()
    for _ in range(600):
        for key in windows.draw(4):
            rid = snapshot.segments[snapshot.data[key][2]][0]['recording_id']
            commands[windows.command[key]] += 1
            if windows.command[key] == 'grasp':
                count[bool(entries[rid].get('newest'))] += 1
    assert abs(count[True] / count.total() - .5) < .05  # Of two recordings against six.
    assert abs(commands['grasp'] / commands.total() - 5 / 7) < .04
    state = windows.state()
    after = [windows.draw(4) for _ in range(5)]
    again = CorrectionWindows(snapshot, seed=7, newest=.5)
    again.restore(state)
    assert [again.draw(4) for _ in range(5)] == after


@pytest.mark.parametrize('weights, shares', [(None, dict(old=.5, large=.25, small=.25)), ({'small': 3.}, dict(old=.5, large=.125, small=.375))])
def test_named_newest_sets_count_by_their_weight_whatever_their_size(lego_data, monkeypatch, weights, shares):  # noqa: F811
    monkeypatch.setattr('so101.corrections.moment_near_goal', lambda trajectory: None)
    place = dict(phrase='place', target_index=1, goal_xy=[.2, 0.], goal_point='resting box centre')
    names = {}
    for name, size in (('old', 4), ('large', 8), ('small', 1)):
        for i in range(size):
            folder = correct(lego_data, f'{name}{i}', f'{name}{i}', 2)
            if name != 'old':
                names[f'{folder.parent.name}/traj_{name}{i}'] = name
    folder = correct(lego_data, 'p0', 'p0', 2, command=place)
    names[f'{folder.parent.name}/traj_p0'] = 'places'  # A set without the drawn command takes no share of it.
    publish_corrections(lego_data.root / 'corrections/first', main_view(lego_data), newest=names, set_weights=weights)
    snapshot = Snapshot(lego_data.root / 'corrections/first/sft')
    entries, windows, count = snapshot.view.report['corrections'], CorrectionWindows(Snapshot(lego_data.root / 'corrections/first/sft'), seed=1, newest=.5), Counter()
    for _ in range(3000):
        key, = windows.draw(1)
        if windows.command[key] == 'grasp':
            count[entries[snapshot.segments[snapshot.data[key][2]][0]['recording_id']].get('newest', 'old')] += 1
    assert set(count) == {'old', 'large', 'small'}
    for name, share in shares.items():
        assert abs(count[name] / count.total() - share) < .04
    snapshot.view.report['set_weights'] = {'unknown': 2.}
    with pytest.raises(ValueError, match='unknown sets'):
        CorrectionWindows(snapshot, newest=.5)


@pytest.mark.parametrize('full, small', [(1, .25), (4, .1)])
def test_a_newest_set_too_small_for_its_share_gets_less(lego_data, monkeypatch, full, small):  # noqa: F811
    monkeypatch.setattr('so101.corrections.moment_near_goal', lambda trajectory: None)
    names = {}
    for name, size in (('old', 4), ('large', 4), ('small', 1)):
        for i in range(size):
            folder = correct(lego_data, f'{name}{i}', f'{name}{i}', 2)
            if name != 'old':
                names[f'{folder.parent.name}/traj_{name}{i}'] = name
    publish_corrections(lego_data.root / 'corrections/first', main_view(lego_data), newest=names)
    snapshot = Snapshot(lego_data.root / 'corrections/first/sft')
    snapshot.view.report['full_from'] = full
    windows, count, drawn = CorrectionWindows(snapshot, seed=1, newest=.5), Counter(), 3000
    for _ in range(drawn):
        key, = windows.draw(1)
        count[snapshot.view.report['corrections'][snapshot.segments[snapshot.data[key][2]][0]['recording_id']].get('newest', 'old')] += 1
    assert abs(count['small'] / drawn - small) < .03 and abs(count['old'] / drawn - .5) < .04  # One of four: a quarter of the weight of the large one.
    snapshot.view.report['full_from'] = 0
    with pytest.raises(ValueError, match='full_from'):
        CorrectionWindows(snapshot, newest=.5)


@pytest.mark.parametrize('marked', [True, False])
def test_of_a_marked_scene_come_one_lie_to_stay_at_and_one_to_turn_for(lego_data, monkeypatch, marked):  # noqa: F811
    monkeypatch.setattr('so101.corrections.moment_near_goal', lambda trajectory: None)
    monkeypatch.setattr('so101.corrections.turned_difference', lambda first, other: '')  # The recordings of this test only carry the mark of a scene.
    for i in range(6):
        correct(lego_data, f'o{i}', f'o{i}', 2)
    stays = {}
    for scene in 'ab':
        for lie in range(4):  # One to stay at, three to turn for.
            folder = correct(lego_data, f'{scene}{lie}', f'{scene}{lie}', 2, entry=dict(turned=dict(id=scene)))
            stays[f'{folder.parent.name}/{folder.name}'] = lie == 0
    for lie in range(3):  # This scene has lost the lie to stay at.
        folder = correct(lego_data, f'c{lie + 1}', f'c{lie + 1}', 2, entry=dict(turned=dict(id='c')))
        stays[f'{folder.parent.name}/{folder.name}'] = False
    publish_corrections(lego_data.root / 'corrections/first', main_view(lego_data), stays=stays if marked else None)
    snapshot = Snapshot(lego_data.root / 'corrections/first/sft')
    entries = snapshot.view.report['corrections']
    assert sum('stay' in entry for entry in entries.values()) == (11 if marked else 0)
    windows, scenes, lone = CorrectionWindows(snapshot, seed=3, turned=1), [], Counter()
    assert {scene for pool in windows.pools['turned'].values() for moments in pool.values() for scene in moments} == ({'a', 'b'} if marked else {'a', 'b', 'c'})
    for _ in range(300):
        rids = [snapshot.segments[snapshot.data[key][2]][0]['recording_id'] for key in windows.draw(8) if windows.state_of.get(key, '').startswith('turned')]
        by = Counter(entries[rid]['turned'] for rid in rids)
        scenes.append(max(by.values()))
        whole = by.most_common(1)[0][0]
        if marked:
            assert {entries[rid]['stay'] for rid in rids if entries[rid]['turned'] == whole} == {True, False}
    assert min(scenes) >= (2 if marked else 3)  # Unmarked, all lies of a scene.
    single = CorrectionWindows(snapshot, seed=3)
    for _ in range(600):
        for key in single.draw(1):
            rid = snapshot.segments[snapshot.data[key][2]][0]['recording_id']
            if entries[rid].get('turned') in ('a', 'b'):
                lone[rid.endswith('0')] += 1
    assert abs(lone[True] / lone.total() - (.5 if marked else .25)) < .12


def test_twins_of_closing_come_together_and_a_twin_without_both_sides_does_not(lego_data, monkeypatch):  # noqa: F811
    monkeypatch.setattr('so101.corrections.moment_near_goal', lambda trajectory: None)
    for i in range(6):
        correct(lego_data, f'o{i}', f'o{i}', 2)
    for twin, states in dict(a=('in place', 'open beside', 'shut beside', 'holds'), b=('in place', 'open beside'), c=('open beside', 'open beside', 'shut beside'), d=(None,)).items():
        for i, state in enumerate(states):
            correct(lego_data, f'{twin}{i}', f'{twin}{i}', 2, entry=dict(closing=dict(state=state or 'in place', twin=twin if state else None)))
    for twin, *sides in (('e', 'holds', 'missed'), ('f', 'moving', 'missed')):  # Their two states have names of their own.
        for made in sides:
            correct(lego_data, f'{twin}-{made}', f'{twin}-{made}', 2, state=f'{twin}-{made}', entry=dict(made=made, twin=twin, same_state=dict(id=f'{twin}-{made}')))
    _, skipped = publish_corrections(lego_data.root / 'corrections/first', main_view(lego_data))
    assert not skipped
    snapshot = Snapshot(lego_data.root / 'corrections/first/sft')
    entries = snapshot.view.report['corrections']
    assert {rid for rid, entry in entries.items() if 'stay' in entry} == {'a0', 'a1', 'b0', 'b1', 'c0', 'c1', 'e-holds', 'e-missed', 'f-moving', 'f-missed'}
    windows = CorrectionWindows(snapshot, seed=3, turned=1)
    assert {scene for pool in windows.pools['turned'].values() for moments in pool.values() for scene in moments} == {'closing a', 'closing b', 'holding e', 'holding f'}
    for _ in range(200):
        rids = {snapshot.segments[snapshot.data[key][2]][0]['recording_id'] for key in windows.draw(8)}
        assert any(pair <= rids for pair in ({'a0', 'a1'}, {'b0', 'b1'}, {'e-holds', 'e-missed'}, {'f-moving', 'f-missed'}))


def test_without_a_share_nothing_changes(lego_data, monkeypatch):  # noqa: F811
    monkeypatch.setattr('so101.corrections.moment_near_goal', lambda trajectory: None)
    snapshot, windows = newest(lego_data, 0.)
    assert not any('newest' in name for name in windows.pools)
    entries = snapshot.view.report['corrections']
    for entry in entries.values():
        entry.pop('newest', None)
    plain = CorrectionWindows(snapshot, seed=1)
    assert [plain.draw(4) for _ in range(20)] == [windows.draw(4) for _ in range(20)]
    with pytest.raises(ValueError, match='no newest'):
        CorrectionWindows(snapshot, newest=.5)
