"""Fail-closed cohort accounting, immutable inputs and exact replay controls."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from so101 import rust_behavior_validation as audit
from so101.rust_behavior_collection import consumer_starts, materialize_sample
from so101.rust_demonstrations import digest


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_frozen_population_no_empty_duplicate_or_escape(tmp_path):
    freeze = dict(schema='rust-lm-behavior-batch-freeze-v1',
        frozen_before_any_world_initialization=True, native_sha256=audit.NATIVE_SHA,
        admitted=False, training_ready=0, worlds=[dict(seed=1, root='seed-1')])
    assert audit.frozen_worlds(tmp_path, freeze)[0][1] == tmp_path/'seed-1'
    for key, value in [('worlds', []), ('worlds', freeze['worlds']*2),
                       ('worlds', [dict(seed=1, root='../outside')]),
                       ('worlds', [dict(seed=1, root='a'), dict(seed=1, root='b')]),
                       ('native_sha256', 'wrong'), ('admitted', True),
                       ('frozen_before_any_world_initialization', False)]:
        with pytest.raises(ValueError):
            audit.frozen_worlds(tmp_path, {**freeze, key: value})


def test_original_per_world_population_schema_preserved(tmp_path):
    families = [dict(seed=1, root='seed-1', independent_standby_offset_m=[0, -.065, .015]),
                dict(seed=2, root='seed-2', independent_standby_offset_m=[.005, -.07, .01])]
    freeze = dict(schema='rust-lm-independent-batch-population-v1',
        population_fixed_before_any_world_or_outcome=True, native_sha256=audit.NATIVE_SHA,
        admitted=False, families=families)
    assert [w for w, _ in audit.frozen_worlds(tmp_path, freeze)] == families
    assert 'standby_offset_m' not in freeze  # Never manufacture a uniform reset.
    with pytest.raises(ValueError, match='prospectively frozen'):
        audit.frozen_worlds(tmp_path, {**freeze, 'population_fixed_before_any_world_or_outcome': False})


def test_family_identity_uses_producer_float_offset_not_manifest_integer_spelling():
    assert audit.frozen_family_id(1, 'template', 'part', [0, -.06, .015]) == audit.frozen_family_id(
        1, 'template', 'part', [0., -.06, .015])
    assert audit.frozen_family_id(1, 'template', 'part', [0, -.06, .015]) != audit.frozen_family_id(
        2, 'template', 'part', [0., -.06, .015])


def test_inventory_hash_size_duplicates_and_symlink_escape(tmp_path):
    p = tmp_path/'data'
    p.write_text('immutable')
    item = dict(path='data', bytes=p.stat().st_size, sha256=digest(p))
    assert audit.verify_inventory(tmp_path, [item]) == {p}
    for entries in [[], [item, item], [{**item, 'bytes': 0}], [{**item, 'sha256': 'wrong'}]]:
        with pytest.raises(ValueError):
            audit.verify_inventory(tmp_path, entries)
    outside = tmp_path.parent/(tmp_path.name+'-outside')
    outside.write_text('outside')
    (tmp_path/'link').symlink_to(outside)
    with pytest.raises(ValueError, match='escapes'):
        audit.inside(tmp_path, 'link')


def contract_fixture(tmp_path, count=54, status='success'):
    rows = [dict(pre=dict(tick=i), post=dict(tick=i+1),
                 action=dict(joint_targets_rad=[i*.001]*6)) for i in range(count)]
    command = dict(command=dict(phrase='view'), family_id='family', split='train', source_scene_sha256='scene')
    q = dict(status=status, consumer=consumer_starts(rows, [status == 'success']*count))
    put(tmp_path/'command.json', command)
    put(tmp_path/'qualification.json', q)
    directory = tmp_path/'consumer-contract'
    directory.mkdir()
    samples = []
    for index in q['consumer']['starts']:
        sample = materialize_sample(rows, index)
        sample.update(command=command['command'], family_id='family', split='train')
        samples.append(sample)
    path = directory/'samples.jsonl'
    path.write_text(''.join(json.dumps(s)+'\n' for s in samples))
    c = dict(admitted=False, training_ready_starts=0, review_pngs_used=False,
        history_steps=4, action_targets=50, qualification=dict(sha256=digest(tmp_path/'qualification.json')),
        command=dict(sha256=digest(tmp_path/'command.json')), source_scene=dict(sha256='scene'),
        samples=dict(path=path.name, sha256=digest(path)), structural_full50_starts=len(samples))
    put(directory/'contract.json', c)
    return rows, command, q, c


def test_full50_samples_and_naturally_short_zero_starts(tmp_path):
    rows, command, q, _ = contract_fixture(tmp_path)
    assert audit.verify_contract(tmp_path, rows, command, q) == 1
    short = tmp_path/'short'
    short.mkdir()
    rows, command, q, _ = contract_fixture(short, 53)
    assert audit.verify_contract(short, rows, command, q) == 0


@pytest.mark.parametrize('change', ['admission', 'horizon', 'samples', 'history'])
def test_contract_rejects_admission_horizon_mutation_and_borrowed_history(tmp_path, change):
    rows, command, q, contract = contract_fixture(tmp_path)
    directory = tmp_path/'consumer-contract'
    if change == 'admission':
        contract['admitted'] = True
    elif change == 'horizon':
        contract['action_targets'] = 1
    else:
        path = directory/'samples.jsonl'
        sample = json.loads(path.read_text())
        sample['history'][0]['previous_command_rad'] = [999.]*6
        path.write_text(json.dumps(sample)+'\n')
        if change == 'history':
            contract['samples']['sha256'] = digest(path)
    put(directory/'contract.json', contract)
    with pytest.raises(ValueError):
        audit.verify_contract(tmp_path, rows, command, q)


def test_failed_attempt_cannot_have_positive_export_even_zero_samples(tmp_path):
    rows, command, q, _ = contract_fixture(tmp_path, 54, 'failed')
    with pytest.raises(ValueError, match='nonpositive'):
        audit.verify_contract(tmp_path, rows, command, q)
    (tmp_path/'consumer-contract/contract.json').unlink()
    assert audit.verify_contract(tmp_path, rows, command, q) == 0


def replay_fixture(monkeypatch):
    world = SimpleNamespace(tick=0)
    world.control = lambda target: None
    world.step = lambda n: setattr(world, 'tick', world.tick+n)
    world.poses = lambda: [[0., 0., 0., 1., 0., 0., 0.]]
    world.arm_poses = lambda: [[0., 0., 0., 1., 0., 0., 0.]]*5
    world.save = lambda: str(world.tick).encode()
    world.configure_settlement = lambda *_: None
    world.settlement = lambda: {'settled': True}
    monkeypatch.setattr(audit, 'capture_state', lambda w: dict(tick=w.tick))
    diag = dict(jaw_loads_n=[0., 0.], max_overlap_m=0., max_static_overlap_m=0.)
    monkeypatch.setattr(audit, 'diagnostics', lambda *_: diag)
    target = [0.]*6
    evidence = dict(tick=1, target_body_id=7, native_command_input_rad=target,
        target_z_m=0., relative_position_m=[0., 0., 0.], relative_quaternion_wxyz=[1., 0., 0., 0.], **diag)
    row = dict(decision_id=1, pre=dict(tick=0), post=dict(tick=1),
        action=dict(joint_targets_rad=target, ticks=1),
        diagnostics=dict(tick_evidence=[evidence], native_ticks_checked=1))
    scene = dict(target_body_id=7, mapping=dict(body_ids=[7]))
    events = {1: dict(snapshot_sha256=hashlib.sha256(b'1').hexdigest())}
    return world, scene, [row], {1: dict(skill='cartesian_delta')}, events


def test_every_tick_and_snapshot_comparison_replayed(monkeypatch):
    world, scene, rows, decisions, events = replay_fixture(monkeypatch)
    end, counts = audit.replay_rows(world, None, scene, rows, decisions, events)
    assert end is world and counts['native_ticks'] == 1
    assert counts['release_geometry_ticks'] == counts['constant_hold_ticks'] == 0
    assert counts['snapshot_byte_comparisons'][0]['bytes_identical'] is True


def test_cross_instance_snapshot_differences_retained_not_called_equal(monkeypatch):
    world, scene, rows, decisions, events = replay_fixture(monkeypatch)
    events[1]['snapshot_sha256'] = 'different-independent-serialization'
    _, counts = audit.replay_rows(world, None, scene, rows, decisions, events)
    comparison = counts['snapshot_byte_comparisons'][0]
    assert comparison['bytes_identical'] is False
    assert comparison['original_sha256'] == 'different-independent-serialization'
    assert comparison['replay_sha256'] == hashlib.sha256(b'1').hexdigest()


def test_original_snapshot_restored_state_must_match(monkeypatch):
    world, scene, rows, decisions, events = replay_fixture(monkeypatch)
    with pytest.raises(ValueError, match='saved decision snapshot state mismatch'):
        audit.replay_rows(world, None, scene, rows, decisions, events,
                          snapshot_loader=lambda _: SimpleNamespace(tick=9))


@pytest.mark.parametrize('change', ['load', 'command', 'post', 'missing_tick'])
def test_replay_rejects_tick_command_state_and_snapshot_mismatches(monkeypatch, change):
    world, scene, rows, decisions, events = replay_fixture(monkeypatch)
    entry = rows[0]['diagnostics']['tick_evidence'][0]
    if change == 'load':
        entry['jaw_loads_n'] = [1., 0.]
    elif change == 'command':
        entry['native_command_input_rad'] = [1.]*6
    elif change == 'post':
        rows[0]['post']['tick'] = 2
    elif change == 'missing_tick':
        rows[0]['action']['ticks'] = 2
    with pytest.raises(ValueError):
        audit.replay_rows(world, None, scene, rows, decisions, events)


def file_pin(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path))


def prefix_fixture(tmp_path):
    root = tmp_path/'seed-1'
    root.mkdir()
    put(root/'scene.json', dict(initial_snapshot=dict(path='initial.snapshot04')))
    for name in ('family-freeze.json', 'model.xml', 'initial.snapshot04'):
        (root/name).write_text('test fixture')
    folder = root/'command-001'
    put(folder/'command.json', {})
    put(folder/'qualification.json', {})
    decision = root/'decision-001'
    for name in ('decision.json', 'result.json', 'frames.jsonl', 'after.snapshot04'):
        put(decision/name, {})
    for i in range(2):
        frame = f'observation-{i:03d}'
        put(root/f'{frame}.json', dict(wrist=frame+'.png', overview=frame+'-overview.png', depth=frame+'.npy'))
        for suffix in ('.png', '-overview.png', '.npy'):
            (root/(frame+suffix)).write_bytes(b'fixture only, never training RGB')
    event = dict(decision_id=1, frames='decision-001/frames.jsonl', snapshot='decision-001/after.snapshot04')
    journal = root/'teacher-events.jsonl'
    journal.write_text(json.dumps(event)+'\n')
    prefix = tmp_path/'immutable-prefix.jsonl'
    prefix.write_bytes(journal.read_bytes())
    freeze = tmp_path/'original-freeze.json'
    put(freeze, dict(original=True))
    controls = [file_pin(Path(audit.__file__).with_name(name)) for name in (
        'rust_behavior_collection.py', 'rust_camera_teacher.py',
        'rust_camera_pixel_support.py', 'rust_release_observer.py')]
    inventory = [file_pin(p) for p in root.rglob('*') if p.is_file() and p != journal]
    checkpoint = dict(schema='rust-lm-postcompletion-prefix-audit-v1',
        original_prospective_population_freeze=file_pin(freeze), control_sources=controls,
        worlds=[dict(seed=1, original_journal_is_growing_not_pinned_as_immutable=str(journal),
            immutable_copied_event_prefix=file_pin(prefix), cutoff_event_count=1,
            last_grasp_event=event, inventory=inventory)])
    return freeze, root, checkpoint


def test_completed_prefix_allows_append_but_never_calls_suffix_qualified(tmp_path):
    freeze, root, checkpoint = prefix_fixture(tmp_path)
    with (root/'teacher-events.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(decision_id=2, outside_audit=True))+'\n')
    put(root/'command-002/command.json', dict(open=True))
    selected, inventory = audit.prefix_inputs(tmp_path, freeze, digest(freeze), [(dict(seed=1), root)], checkpoint)
    assert selected[1]['command_paths'] == [root/'command-001/command.json']
    assert audit.jsonl(selected[1]['events_path']) == [checkpoint['worlds'][0]['last_grasp_event']]
    assert root/'teacher-events.jsonl' not in audit.verify_inventory(tmp_path, inventory)


@pytest.mark.parametrize('change', ['freeze', 'prefix_hash', 'original_prefix', 'mutable_journal',
                                    'missing_tape', 'skipped_command', 'missing_world', 'missing_control'])
def test_completed_prefix_rejects_bad_population_scope_or_mutation(tmp_path, change):
    freeze, root, checkpoint = prefix_fixture(tmp_path)
    entry = checkpoint['worlds'][0]
    if change == 'freeze':
        checkpoint['original_prospective_population_freeze']['sha256'] = 'wrong'
    elif change == 'prefix_hash':
        entry['immutable_copied_event_prefix']['sha256'] = 'wrong'
    elif change == 'original_prefix':
        (root/'teacher-events.jsonl').write_text(json.dumps(dict(decision_id=999))+'\n')
    elif change == 'mutable_journal':
        entry['inventory'].append(file_pin(root/'teacher-events.jsonl'))
    elif change == 'missing_tape':
        entry['inventory'] = [p for p in entry['inventory'] if not p['path'].endswith('frames.jsonl')]
    elif change == 'skipped_command':
        entry['inventory'] = [p for p in entry['inventory'] if not p['path'].endswith('command-001/command.json')]
        put(root/'command-002/command.json', {})
        entry['inventory'].append(file_pin(root/'command-002/command.json'))
    elif change == 'missing_world':
        checkpoint['worlds'] = []
    else:
        checkpoint['control_sources'].pop()
    with pytest.raises(ValueError):
        audit.prefix_inputs(tmp_path, freeze, digest(freeze), [(dict(seed=1), root)], checkpoint)


def test_observer_cannot_mutate_native_state(monkeypatch):
    world, scene, rows, decisions, events = replay_fixture(monkeypatch)
    rows[0]['diagnostics']['tick_evidence'][0]['release_geometry'] = {'gap': 0.}
    def measure(_):
        world.tick += 1
        return {'gap': 0.}
    with pytest.raises(ValueError, match='observer changed'):
        audit.replay_rows(world, SimpleNamespace(measure=measure), scene, rows, decisions, events)
