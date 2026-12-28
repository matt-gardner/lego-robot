"""Corrections of our planner: only its own part is ever a target, and they reach the model through the ordinary loader."""
from collections import Counter
import json
import shutil

import numpy as np
import pytest

pytest.importorskip('torch')

from lego_data_fixture import lego_data  # noqa: F401
from so101.control_model.rolling_native_loader import LABELS
from so101.control_model.rolling_resident import Snapshot
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.corrections import CorrectionBatches, CorrectionWindows, decision_frame, input_difference, publish_corrections
from so101.sft_view import SftView, add_new
from so101.trajectory_data import encode_actions, encode_joints, load_trajectory, save_trajectory, shared

DECISION = 30  # The frame at which the planner takes over; ten ticks per frame here.


def correct(data, name, attempt='p001a', decision=0, frames=120, drop=(), pile='pile_0005', tick=DECISION * 10, entry=None, state=None, nudge=0., rest=None, **changes):
    """A recording whose policy part asks for targets nobody may learn: all joints at 1.5. Recordings with one ``state`` begin alike."""
    source = load_trajectory(data.recording('source-' + (state or name), frames=frames, pile=pile))
    channels = {key: np.array(source[key]) for key in source}
    channels['requested_joint_targets_rad'][:DECISION * 10] = 1.5
    channels['applied_joint_targets_rad'][3] += nudge
    if rest:  # The arm stands still from this frame on.
        for key in ('requested_joint_targets_rad', 'applied_joint_targets_rad', 'tick_joint_positions_rad'):
            channels[key][rest * 10:] = channels[key][rest * 10]
        channels['joint_positions_rad'] = channels['tick_joint_positions_rad'][::10]
    entry = {**dict(attempt=attempt, decision=decision, decision_tick=tick, kind='carry on', weights='w', state_repeats=True), **(entry or {})}
    for key in drop:
        del entry[key]
    doc = {**json.loads((source.folder / 'trajectory.json').read_text()), 'trajectory_id': 'traj_' + name, 'recording_id': name, 'recording_sha256': name.encode().hex().ljust(64, '0'),
           'correction': entry, **changes}
    folder = save_trajectory(data.root / 'corrections/first/trajectories', doc, channels)
    shutil.rmtree(source.folder)
    return folder


def main_view(data, held=()):
    data.recording('ordinary', frames=120)
    for name in held:
        data.recording(name, pile='pile_0009', frames=120)
    return data.view(held=held)[0]


def test_only_the_planners_targets_are_learned_and_the_policys_frames_are_history(lego_data):
    main = main_view(lego_data)
    folder = correct(lego_data, 'c1')
    view, skipped = publish_corrections(lego_data.root / 'corrections/first', main)
    assert not skipped and view.report['normalization'] == main.report['normalization']
    (key, spec), = view.report['segments'].items()
    t = load_trajectory(folder)
    assert decision_frame(t) == DECISION and spec['range'][0] == DECISION - 3 and spec['offsets'][0] == 3
    _, rows = view.segment(key)
    forbidden = encode_joints(np.full(6, 1.5), t.joint_limits)
    for offset in spec['offsets']:
        targets = np.array([row['action'] for row in rows[offset:offset + 50]])
        assert rows[offset]['source_frame'] >= DECISION and not np.isclose(targets, forbidden).any()
    # Row k is the request of the tick that begins at frame k after the decision; the history is what the policy did.
    first = rows[3:53]
    assert np.allclose([row['action'] for row in first], encode_joints(t['requested_joint_targets_rad'][(DECISION + np.arange(50)) * 10], t.joint_limits))
    assert np.allclose([row['state'] for row in rows[:4]], encode_joints(t['joint_positions_rad'][DECISION - 3:DECISION + 1], t.joint_limits))
    assert np.allclose(rows[3]['previous_applied'], encode_joints(t['applied_joint_targets_rad'][DECISION * 10 - 1], t.joint_limits))


def test_the_main_view_never_takes_a_correction_in(lego_data):
    main = main_view(lego_data)
    folder = correct(lego_data, 'c1')
    shutil.copytree(folder, lego_data.root / 'trajectories/pile_0005/traj_c1')  # Put there by mistake.
    report = SftView(main.root).report
    assert add_new(report, lego_data.root / 'trajectories') == {'c1': 'a correction, which has a view of its own'}
    assert 'c1' not in report['recordings']


def test_piles_and_robot_are_found_above_a_set_and_beside_the_recordings(lego_data):
    main_view(lego_data)
    assert load_trajectory(correct(lego_data, 'c1')).validate().pile.sha256
    assert shared(lego_data.root / 'corrections/first', 'piles') == lego_data.root / 'piles' == shared(lego_data.root, 'piles')
    assert shared('/nowhere/at/all', 'piles').as_posix() == '/nowhere/at/all/piles'


@pytest.mark.parametrize('changes, reason', [
    (dict(success=False), 'not a confirmed success'),
    (dict(tick=DECISION * 10 + 1), 'decision_tick 301 is not on a camera frame'),
    (dict(tick=20), 'too little history before the decision'),
    (dict(drop=['state_repeats']), 'the state at the decision is not the one the policy reached'),
    (dict(drop=['attempt', 'kind']), 'its correction entry lacks attempt, kind'),
    (dict(pile='pile_0009'), 'its pile is kept for validation'),
    (dict(sft_exclusion='withdrawn'), 'withdrawn'),
    (dict(frames=DECISION + 52), 'less than 52 frames of the planner'),
])
def test_what_cannot_be_used_is_left_out_with_its_reason(lego_data, changes, reason):
    main = main_view(lego_data, held=['kept'])
    correct(lego_data, 'good')
    correct(lego_data, 'bad', **changes)
    view, skipped = publish_corrections(lego_data.root / 'corrections/first', main)
    assert skipped == {'bad': reason} and list(view.report['recordings']) == ['good']


def test_a_correction_with_just_enough_frames_gives_the_decision_window(lego_data):
    main = main_view(lego_data)
    correct(lego_data, 'c1', frames=DECISION + 53)  # The last frame has no request of its own.
    view, _ = publish_corrections(lego_data.root / 'corrections/first', main)
    assert next(iter(view.report['segments'].values()))['offsets'] == [3, 4]  # The ordinary rule for ranges asks for one frame more than a window.


def several(lego_data):
    main = main_view(lego_data)
    for name, attempt, decision in (('a0', 'p001a', 0), ('a1', 'p001a', 1), ('a2', 'p001a', 1), ('b0', 'p002a', 0)):
        correct(lego_data, name, attempt, decision)
    publish_corrections(lego_data.root / 'corrections/first', main)
    return Snapshot(lego_data.root / 'corrections/first/sft')


def test_attempts_count_the_same_and_decisions_get_their_share(lego_data):
    snapshot = several(lego_data)
    windows, count, first = CorrectionWindows(snapshot, seed=3, at_decision=.5), {}, 0
    for _ in range(400):
        for key in windows.draw(2):
            recording = snapshot.segments[snapshot.data[key][2]][0]['recording_id']
            count[recording[0]] = count.get(recording[0], 0) + 1
            first += key.endswith(f':{DECISION}')
    assert count == {'a': 400, 'b': 400} and 340 < first < 460
    only = CorrectionWindows(snapshot, at_decision=1.)
    assert all(key.endswith(f':{DECISION}') for _ in range(20) for key in only.draw(2))
    many = windows.draw(60)
    assert len(set(many)) == 60
    with pytest.raises(ValueError, match='there are only'):
        windows.draw(10 ** 6)


def test_the_choice_continues_from_a_saved_state(lego_data):
    snapshot = several(lego_data)
    one = CorrectionWindows(snapshot, seed=5)
    one.draw(7)
    state = json.loads(json.dumps(one.state()))
    after = [one.draw(3) for _ in range(5)]
    two = CorrectionWindows(snapshot, seed=99)
    two.restore(state)
    assert [two.draw(3) for _ in range(5)] == after
    with pytest.raises(ValueError, match='another view'):
        two.restore(dict(state, pin='0' * 64))


def test_a_reserved_set_gives_every_batch_one_whole_state_and_changes_no_other_draw(lego_data):
    def attempt(name, state=None, **changes):
        return correct(lego_data, name, state or name, entry=dict(same_state=dict(id=state)) if state else None, state=state, **changes)

    main = main_view(lego_data)
    for name in ('a', 'b', 'c', 'd'):
        attempt(name)
    for name in ('s0', 's1'):  # An ordinary state with two targets.
        attempt(name, 's')
    publish_corrections(lego_data.root / 'corrections/first', main)
    before = Snapshot(lego_data.root / 'corrections/first/sft')
    made = [attempt(f'{state}{i}', state) for state in ('x', 'y', 'z') for i in range(3)]
    publish_corrections(lego_data.root / 'corrections/first', main, newest={f'{folder.parent.name}/{folder.name}': 'endings' for folder in made})
    snapshot = Snapshot(lego_data.root / 'corrections/first/sft')
    settings = dict(seed=4, at_decision=.8, groups=1)
    old, new = CorrectionWindows(before, **settings), CorrectionWindows(snapshot, reserved='endings', **settings)
    seen = []
    for step in range(12):
        keys = new.draw(9)
        assert keys[3:] == old.draw(6)  # As if the reserved set were not there.
        assert len({new.state_of[key] for key in keys[:3]}) == 1 and len(set(keys[:3])) == 3 and all(key.endswith(f':{DECISION}') for key in keys[:3])
        seen.append(new.state_of[keys[0]])
    assert all(len(set(seen[i:i + 3])) == 3 for i in range(0, 12, 3))  # Every round has each state once.
    state = json.loads(json.dumps(new.state()))
    after = [new.draw(9) for _ in range(5)]
    again = CorrectionWindows(snapshot, reserved='endings', **{**settings, 'seed': 77})
    again.restore(state)
    assert [again.draw(9) for _ in range(5)] == after
    with pytest.raises(ValueError, match='another reserved set'):
        CorrectionWindows(snapshot, **settings).restore(state)
    with pytest.raises(ValueError, match='no states with several targets'):
        CorrectionWindows(snapshot, reserved='unknown')
    assert 'reserved' not in CorrectionWindows(snapshot, **settings).state()
    # Beside fixed portions the reserved state stays whole, too.
    more = [attempt(f'n{i}') for i in range(4)]
    publish_corrections(lego_data.root / 'corrections/first', main, newest={f'{folder.parent.name}/{folder.name}': name for made_, name in ((made, 'endings'), (more, 'round')) for folder in made_})
    snapshot = Snapshot(lego_data.root / 'corrections/first/sft')
    both = CorrectionWindows(snapshot, reserved='endings', instead=dict(portions=[dict(sets=['round'], count=4)], of=[]), **settings)
    entries = snapshot.view.report['corrections']
    for _ in range(12):
        names = [entries[snapshot.segments[snapshot.data[key][2]][0]['recording_id']].get('newest') for key in both.draw(9)]
        assert names[:3] == ['endings'] * 3 and names.count('endings') == 3 and names[-4:] == ['round'] * 4 and names.count('round') == 4
    with pytest.raises(ValueError, match='no room'):
        CorrectionWindows(snapshot, reserved='endings', instead=dict(portions=[dict(sets=['round'], count=7)], of=[]), **settings).draw(9)


def test_named_sets_take_the_place_of_older_single_grasps_and_of_nothing_else(lego_data, monkeypatch):
    monkeypatch.setattr('so101.corrections.moment_near_goal', lambda trajectory: None)
    main, place = main_view(lego_data), dict(phrase='place', target_index=1, goal_xy=[.2, 0.], goal_point='resting box centre')
    for i in range(6):
        correct(lego_data, f'o{i}', f'o{i}')
    for name in ('s0', 's1'):  # A state with two targets: a group, no single windows.
        correct(lego_data, name, 's', entry=dict(same_state=dict(id='s')), state='s')
    names = {}
    for kind, size, extra in (('t', 4, {}), ('c', 4, {}), ('p', 3, dict(command=place))):
        for i in range(size):
            folder = correct(lego_data, f'{kind}{i}', f'{kind}{i}', **extra)
            names[f'{folder.parent.name}/{folder.name}'] = {'t': 'attempts', 'c': 'close', 'p': 'places'}[kind]
    publish_corrections(lego_data.root / 'corrections/first', main, newest=names)
    before = Snapshot(lego_data.root / 'corrections/first/sft')
    for kind, size in (('A', 5), ('D', 3)):
        for i in range(size):
            folder = correct(lego_data, f'{kind}{i}', f'{kind}{i}')
            names[f'{folder.parent.name}/{folder.name}'] = f'heap-{kind}'
    publish_corrections(lego_data.root / 'corrections/first', main, newest=names, set_weights={'heap-A': 3., 'heap-D': 1.})
    snapshot, settings = Snapshot(lego_data.root / 'corrections/first/sft'), dict(seed=4, at_decision=.8, groups=1, newest=.5)
    instead = dict(sets=['heap-A', 'heap-D'], count=3, of=['attempts'])
    old, new = CorrectionWindows(before, **settings), CorrectionWindows(snapshot, instead=instead, **settings)
    entries = snapshot.view.report['corrections']
    from_set = lambda key: entries[snapshot.segments[snapshot.data[key][2]][0]['recording_id']].get('newest')
    count, order = {}, []
    for _ in range(300):
        was, now = old.draw(10), new.draw(10)
        gave, stood = [a for a, b in zip(was, now) if a != b], [a for a, b in zip(was, now) if a == b]
        came = [b for a, b in zip(was, now) if a != b]
        may = [key for key in was if old.command[key] == 'grasp' and key not in old.state_of and from_set(key) in (None, 'attempts')]
        assert len(gave) == min(3, len(may)) and set(gave) <= set(may) and not any(str(from_set(key)).startswith('heap') for key in stood)
        assert sum(from_set(key) is None for key in gave) == min(3, sum(from_set(key) is None for key in may))  # The older ones first.
        assert all(from_set(key).startswith('heap') for key in came) and len(set(now)) == 10
        order += came
        for key in came:
            count[from_set(key)] = count.get(from_set(key), 0) + 1
    assert abs(count['heap-A'] / len(order) - .75) < .06
    for kind in ('heap-A', 'heap-D'):  # In rounds, so no attempt is ahead of another by more than one.
        own = [key.split(':')[0] for key in order if from_set(key) == kind]
        times = [own.count(name) for name in set(own)]
        assert len(times) == {'heap-A': 5, 'heap-D': 3}[kind] and max(times) - min(times) <= 1
    state = json.loads(json.dumps(new.state()))
    after = [new.draw(10) for _ in range(5)]
    again = CorrectionWindows(snapshot, instead=instead, **{**settings, 'seed': 77})
    again.restore(state)
    assert [again.draw(10) for _ in range(5)] == after and 'instead' not in CorrectionWindows(snapshot, **settings).state()
    with pytest.raises(ValueError, match='other sets that take the place'):
        CorrectionWindows(snapshot, **settings).restore(state)
    listed = CorrectionWindows(snapshot, instead=[instead], **settings)  # A list with one rule draws the same.
    same = CorrectionWindows(snapshot, instead=instead, **settings)
    assert [listed.draw(10) for _ in range(20)] == [same.draw(10) for _ in range(20)]
    rules = [dict(instead, sets=['heap-A'], count=2, keep=['close and lift']), dict(sets=['places'], count=1, of=[], command='place', keep=['near goal'])]
    two, moved = CorrectionWindows(snapshot, instead=rules, **settings), 0
    before_two = CorrectionWindows(snapshot, instead=[dict(rules[0], sets=['heap-A', 'heap-D']), rules[1]], **settings)
    for _ in range(50):
        now = before_two.draw(10)
        moved += sum(from_set(key) == 'places' for key in now)
        assert all(two.command[key] == 'place' for key in now if from_set(key) == 'places') and len(set(now)) == 10
    assert moved == 0  # Without other places there is none that could give way.
    portions = dict(portions=[dict(sets=['heap-A'], count=3, at_decision=.3), dict(sets=['heap-D'], count=2)], of=['attempts'], least_other=1)
    fixed = CorrectionWindows(snapshot, instead=portions, **settings)
    for step in range(60):
        now = fixed.draw(10)
        assert len(set(now)) == len(now) == 10 and Counter(from_set(key) for key in now if str(from_set(key)).startswith('heap')) == {'heap-A': 3, 'heap-D': 2}
        if step == 30:
            state, follows = json.loads(json.dumps(fixed.state())), [fixed.draw(10) for _ in range(5)]
            again = CorrectionWindows(snapshot, instead=portions, **{**settings, 'seed': 5})
            again.restore(state)
            assert [again.draw(10) for _ in range(5)] == follows
    # Swapped sets: the batch is the one drawn without them, but for single windows of the same command and kind.
    file = lego_data.root / 'kinds.json'
    middle = int(np.median([int(key.rsplit(':', 1)[1]) for key in snapshot.data]))
    file.write_text(json.dumps({rid: [[0, 'far'], [middle, 'near']] for rid in entries if entries[rid].get('newest') != 'places'}))
    swap = dict(swap=dict(sets=['heap-A', 'heap-D'], count=2, limit=6, at_decision=.4, kinds=str(file)))
    old, new, used = CorrectionWindows(before, **settings), CorrectionWindows(snapshot, instead=swap, **settings), Counter()
    kind = lambda key: (new.command[key], new.kind_of(key))
    for step in range(60):
        was, now = old.draw(10), new.draw(10)
        pairs = [(a, b) for a, b in zip(was, now) if a != b]
        assert len(pairs) <= 2 and len(set(now)) == 10 and all(kind(a) == kind(b) and from_set(b).startswith('heap') and old.command[a] == 'grasp' and a not in old.state_of for a, b in pairs)
        used.update(new.recording[b] for _, b in pairs)
        if step == 5:
            state, follows = json.loads(json.dumps(new.state())), CorrectionWindows(snapshot, instead=swap, **{**settings, 'seed': 5})
            follows.restore(state)
        elif 5 < step < 12:
            assert follows.draw(10) == now
    assert len(used) == 8 and max(used.values()) == 6
    later, on = CorrectionWindows(before, **settings), CorrectionWindows(snapshot, instead=dict(swap=dict(swap['swap'], skip=[7, 10])), **settings)
    [later.draw(10) for _ in range(7)]
    assert all(sum(a != b for a, b in zip(later.draw(10), on.draw(10))) <= 2 for _ in range(10)) and sum(on.used.values()) > 0
    with pytest.raises(ValueError, match='swap stands alone'):
        CorrectionWindows(snapshot, instead=dict(swap, home={}), **settings)
    whole = lego_data.root / 'closes.json'  # One older grasp from home stays, whenever the batch has one.
    one = min(rid for rid, row in entries.items() if row.get('newest') is None and not row.get('same_state'))
    whole.write_text(json.dumps({rid: dict(closes=10 ** 6 if rid == one else None) for rid in entries}))
    tight = dict(portions, portions=[dict(sets=['heap-A'], count=5), dict(sets=['heap-D'], count=3)])  # Two of ten are left for the others.
    kept = CorrectionWindows(snapshot, instead=dict(tight, home=dict(file=str(whole), frames=75, count=1)), **settings)
    plain = CorrectionWindows(snapshot, instead=tight, **settings)
    older = lambda batch: sum(key in kept.home for key in batch)
    assert kept.home and not any(from_set(key) for key in kept.home)
    pairs = [(older(plain.draw(10)), older(kept.draw(10))) for _ in range(100)]
    assert all(b >= min(a, 1) for a, b in pairs) and sum(b > 0 for _, b in pairs) > sum(a > 0 for a, _ in pairs)
    for wrong in (dict(portions=[]), dict(portions, of=['heap-A']), dict(portions, portions=portions['portions'] * 2), dict(portions, portions=[dict(sets=['heap-A'], count=0)])):
        with pytest.raises(ValueError):
            CorrectionWindows(snapshot, instead=wrong, **settings)
    with pytest.raises(ValueError, match='is no place'):
        CorrectionWindows(snapshot, instead=dict(instead, command='place'), **settings)
    for wrong in ([], [instead, instead], [dict(instead, sets=['heap-A']), dict(instead, sets=['heap-D'], of=['heap-A'])]):
        with pytest.raises(ValueError, match='instead needs'):
            CorrectionWindows(snapshot, instead=wrong, **settings)
    for wrong in (dict(instead, command='throw'), dict(instead, keep=['never'])):
        with pytest.raises(ValueError, match='unknown command or moment'):
            CorrectionWindows(snapshot, instead=wrong, **settings)
    for wrong, reason in ((dict(instead, sets=['unknown']), 'no newest sets named'), (dict(instead, sets=['places']), 'is no grasp'), (dict(instead, count=0), 'instead needs'), (dict(instead, of=['heap-A']), 'instead needs')):
        with pytest.raises(ValueError, match=reason):
            CorrectionWindows(snapshot, instead=wrong, **settings)


class Pool:
    """Stands in for the render processes. The picture's value and the box tell which window was asked for."""

    def __init__(self):
        self.jobs, self.shifted = {}, []

    def submit(self, slot, ordinal, request):
        self.jobs[slot] = ordinal, request
        self.shifted.append(request['off_path_seed'])

    def poll_ready(self, slot):
        return slot in self.jobs

    def result(self, slot, ordinal, timeout):
        import hashlib

        token, request = self.jobs.pop(slot)
        assert token == ordinal
        rgb = np.full((240, 320, 3), request['frames'][0], np.uint8)
        label = dict(amodal_valid=[1.], amodal_features=[[0.] * 5], amodal_sights=[[request['frames'][0] / 100.] * 9], command_visibility=[1.], command_depth_m=[.2], command_depth_valid=[1.], command_center_valid=[1.])
        assert label.keys() == set(LABELS)
        labels = [dict(label, tick=tick, source_frame=frame, command_roles=request['roles']) for tick, frame in zip(request['ticks'], request['frames'])]
        last = dict(recording_sha256=request['episode']['recording_sha256'], sample_index=request['offset'], tick=request['ticks'][0], images=[dict(sha256=hashlib.sha256(rgb.tobytes()).hexdigest())])
        return dict(rgb=rgb, labels=labels, last=last, accounting={}, telemetry={})

    def close(self):
        pass


def test_batches_come_through_the_ordinary_sample_assembly_with_the_models_scaling(lego_data):
    snapshot = several(lego_data)
    scaling = dict(state_mean=[1.] * 6, state_std=[2.] * 6, action_mean=[0.] * 6, action_std=[1.] * 6, offset_std=(np.arange(1, 51)[:, None] * np.ones(6)).tolist())

    def make(root):
        return EntityTrajectoryDataset(root, 50, 4, 2, normalization=scaling, wrist_rgb_provider=object(), current_rgb_only=True, box_sights=True)

    batches = CorrectionBatches(snapshot.store, make, at_decision=1., workers=2, pool=Pool())
    keys = [key for key in batches.snapshot.data if key.endswith(f':{DECISION}')]
    for key, packet in zip(keys, batches.packets(keys), strict=True):
        sample, (_, _, segment, _, _) = packet['sample'], batches.snapshot.data[key]
        t = load_trajectory(lego_data.root / 'corrections/first/trajectories' / batches.snapshot.view.report['segments'][segment]['trajectory'])
        applied = encode_joints(t['applied_joint_targets_rad'][DECISION * 10 - 1], t.joint_limits)
        wanted = encode_actions(encode_joints(t['requested_joint_targets_rad'][(DECISION + np.arange(50)) * 10], t.joint_limits), applied, scaling)
        assert np.allclose(sample['actions'], wanted, atol=1e-4) and int(sample['images'][0, 0, 0, 0]) == DECISION
    batch = batches.batch(3)
    assert tuple(batch['images'].shape) == (3, 1, 3, 240, 320) and float(batch['images'].max()) <= 1 and tuple(batch['actions'].shape) == (3, 50, 6)
    assert set(batches.pool.shifted) == {None}


def test_a_rebuilt_input_is_compared_with_what_the_policy_saw():
    sample = {name: np.ones((2, 3)) for name in ('history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')}
    sample['images'] = np.full((1, 3, 4, 4), 7, np.uint8)
    seen = {name: np.stack([np.zeros_like(value), value]) for name, value in sample.items()}
    assert set(input_difference(sample, seen, 1).values()) == {0.}
    seen['images'][1, 0, 0, 0, 0] = 9
    seen['entity_box'][1, 0, 0] = .5
    found = input_difference(sample, seen, 1)
    assert found['images'] == 2 and found['images_share'] == 1 / 48 and found['entity_box'] == .5


def test_nearly_there_and_then_stay_is_learned_with_the_recorded_hold(lego_data):
    main = main_view(lego_data)
    correct(lego_data, 'near', frames=140, rest=DECISION + 20)
    view, skipped = publish_corrections(lego_data.root / 'corrections/first', main)
    found = [spec['range'][0] + i for spec in view.report['segments'].values() for i in spec['offsets']]
    # From the decision to where the arm comes to rest, each once, although no window fits into the motion alone.
    assert not skipped and sorted(found) == list(range(DECISION, DECISION + 22))
    correct(lego_data, 'short', frames=DECISION + 60, rest=DECISION + 20)
    view, _ = publish_corrections(lego_data.root / 'corrections/first', main)
    assert max(spec['range'][0] + max(spec['offsets']) for spec in view.report['segments'].values() if spec['trajectory'].endswith('short')) < DECISION + 10  # Never past the end of what was recorded.


def test_a_window_that_asks_for_a_jump_is_left_out():
    from so101.corrections import LARGEST, within_reach

    scale = dict(offset_std=np.ones((50, 6)).tolist())
    rows = [dict(action=[0.] * 6, previous_applied=[0.] * 6) for _ in range(60)]
    assert within_reach(rows, [3, 4, 5], scale) == [3, 4, 5]
    rows[4] = dict(action=[0.] * 6, previous_applied=[LARGEST + 1] + [0.] * 5)  # The order was far off here and comes back at once.
    assert within_reach(rows, [3, 4, 5], scale) == [3, 5]
    rows[5] = dict(action=[0.] * 6, previous_applied=[0.] * 5 + [50.])  # The gripper presses; that is its grip.
    assert within_reach(rows, [3, 4, 5], scale) == [3, 5]


def test_single_windows_left_out_are_counted_in_the_view(lego_data):
    main = main_view(lego_data)
    main.report['normalization'] = dict(main.report['normalization'], offset_std=np.full((50, 6), 1.).tolist())
    folder = correct(lego_data, 'c1')
    plain = load_trajectory(folder)
    jump = {key: np.array(plain[key]) for key in plain}
    jump['applied_joint_targets_rad'][DECISION * 10 - 1, 0] += .5  # Only at the decision the order is far off.
    doc = json.loads((folder / 'trajectory.json').read_text())
    shutil.rmtree(folder)
    save_trajectory(lego_data.root / 'corrections/first/trajectories', {key: value for key, value in doc.items() if key != 'motion_sha256'}, jump)
    scale = np.full((50, 6), 40.)  # Its ordinary motion is well within reach.
    scale[:, 0] = 3.
    main.report['normalization']['offset_std'] = scale.tolist()
    view, skipped = publish_corrections(lego_data.root / 'corrections/first', main)
    first = min(spec['range'][0] + spec['offsets'][0] for spec in view.report['segments'].values())
    assert not skipped and view.report['jumping_windows']['c1'] >= 1 and first > DECISION


@pytest.mark.parametrize('lies, room', [(2, 12), (3, 12), (3, 10), (4, 7)])
def test_more_scenes_come_whole_with_the_lie_at_which_the_hand_stays_and_the_least_used_first(lies, room):
    windows = CorrectionWindows.__new__(CorrectionWindows)
    windows.more, windows.used, windows.lies_rng = dict(sets=['turns'], count=room // lies, lies=lies), Counter(), np.random.default_rng(3)
    windows.lies = {f's{i}': ([f's{i} stay'], [f's{i} turn {k}' for k in range(1 + i % 3)]) for i in range(30)}
    for _ in range(40):
        own = windows._more_scenes(room)
        sides = Counter(key.split()[0] for key in own)
        assert len(own) == len(set(own)) == room and all(f'{scene} stay' in own and 2 <= n <= lies for scene, n in sides.items())
    if lies == 2:  # Every scene gives one of each, so all come equally often.
        assert max(windows.used.values()) - min(windows.used.values()) <= 1 and len(windows.used) == 30

