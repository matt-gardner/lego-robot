"""Synthetic ordinary-file fixtures ONLY; no native imports, snapshots or dynamics.

Fixture .snapshot04/.png/.npy are arbitrary bytes, not real native/render data.
Only file integrity/preparation is tested; no qualification or visual proof.
"""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from so101 import rust_behavior_handoff as h


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, bytes):
        path.write_bytes(obj)
    else:
        path.write_text(json.dumps(obj, sort_keys=True) + '\n')
    return path


def jl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(x, sort_keys=True) + '\n' for x in records))


def pin(path):
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': h.digest(path)}


class Packet:
    def __init__(self, base):
        self.base = base
        self.out = base / 'handoff'
        self.out.mkdir(parents=True)
        self.inventory = self.out / 'inventory.json'
        self.freeze = base / 'freeze.json'
        self.packet = {}

    def seal(self):
        def refresh(obj):
            if isinstance(obj, dict):
                if {'path', 'bytes', 'sha256'} <= obj.keys() and Path(obj['path']).exists():
                    obj.update(pin(Path(obj['path'])))
                for child in obj.values():
                    refresh(child)
            elif isinstance(obj, list):
                for child in obj:
                    refresh(child)
        refresh(self.packet)
        put(self.inventory, self.packet)

    def prepare(self, **kwargs):
        self.seal()
        return h.prepare_handoff(self.inventory, self.freeze,
                                 expected_inventory_sha256=h.digest(self.inventory),
                                 expected_freeze_sha256=h.digest(self.freeze), **kwargs)

    def root(self, seed):
        return self.base / f'seed-{seed}'

    def entry(self, seed):
        return next(x for x in self.packet['worlds'] if x['root'] == f'seed-{seed}')

    def edit(self, relative, **changes):
        path = self.base / relative; obj = h.load(path); obj.update(changes); put(path, obj)


@pytest.fixture
def packet(tmp_path, monkeypatch):
    fixture = Packet(tmp_path / 'inputs')
    base, out = fixture.base, fixture.out
    native = put(base / 'native-bytes.bin', b'synthetic-not-a-native-library')
    monkeypatch.setattr(h, 'NATIVE', h.digest(native))
    controls = [pin(put(base / 'source' / name, ('synthetic-' + name).encode())) for name in sorted(h.CONTROL_NAMES)]
    hashes = {Path(x['path']).name: x['sha256'] for x in controls}
    specs = [{'seed': seed, 'part_id': values[0], 'root': f'seed-{seed}',
              'independent_standby_offset_m': [0., -.065, .015]} for seed, values in h.POPULATION.items()]
    put(fixture.freeze, {'schema': 'rust-lm-independent-batch-population-v1',
                        'population_fixed_before_any_world_or_outcome': True,
                        'producer_commit': h.SOURCE, 'native_sha256': h.NATIVE,
                        'admitted': False, 'families': specs})
    worlds, boundaries = [], []
    for spec in specs:
        seed = spec['seed']; root = fixture.root(seed); root.mkdir()
        initial = put(root / 'initial.snapshot04', b'synthetic-initial')
        xml = put(root / 'model.xml', b'synthetic-not-real-geometry')
        template = put(base / 'source/template.xml', b'synthetic-template')
        # Synthetic ordinary metadata is constructed with a valid TRAIN hash;
        # this is NOT outcome selection in any collected dataset.
        for nonce in range(1000):
            part_manifest = put(root / 'part-manifest.json', {'synthetic': True, 'nonce': nonce})
            family_id = hashlib.sha256(json.dumps({'schema': 'rust-lm-behavior-trajectories-v2',
                'seed': seed, 'template': h.digest(template), 'part': h.digest(part_manifest),
                'standby_offset_m': spec['independent_standby_offset_m']},
                sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
            if int(hashlib.sha256(('rust-v1:' + family_id).encode()).hexdigest(), 16) / 2**256 >= .2:
                break
        else:
            raise AssertionError('synthetic hash fixture construction failed')
        family = put(root / 'family-freeze.json', {'family_id': family_id, 'part_id': spec['part_id'],
                     'split': 'train', 'frozen_before_world_initialization': True,
                     'standby_offset_m': spec['independent_standby_offset_m'], 'part_sha256': h.digest(part_manifest)})
        scene = put(root / 'scene.json', {'family_id': family_id, 'frozen_family_split': 'train',
                    'scene_xml_path': str(xml), 'scene_xml_sha256': h.digest(xml),
                    'source_part_manifest': str(part_manifest), 'source_part_manifest_sha256': h.digest(part_manifest),
                    'source_robot_template': str(template), 'source_robot_template_sha256': h.digest(template),
                    'family_freeze_sha256': h.digest(family), 'source_commit': h.SOURCE,
                    'standby_offset_m': spec['independent_standby_offset_m'],
                    'seed': seed, 'physics': {'native_sha256': h.NATIVE}, 'admitted': False,
                    'producer_sha256': hashes['rust_behavior_collection.py'],
                    'wrapper_sha256': hashes['rust_camera_teacher.py'],
                    'initial_snapshot': {'path': initial.name, 'sha256': h.digest(initial)},
                    'initial_state': {'tick': 0}})
        tick, decision_id = 0, 0
        def observation(frame, tick):
            wrist = put(root / (frame + '-wrist.png'), ('fake-wrist-' + frame).encode())
            overview = put(root / (frame + '-overview.png'), b'fake-overview')
            depth = put(root / (frame + '-depth.npy'), b'fake-depth')
            side = put(root / (frame + '-side.png'), b'fake-side')
            put(root / (frame + '.json'), {'frame_id': frame, 'tick': tick,
                'wrist': wrist.name, 'wrist_sha256': h.digest(wrist), 'overview': overview.name,
                'overview_sha256': h.digest(overview), 'depth': depth.name,
                'camera': {'width': 640, 'height': 480}})
            aux = {'frame_id': frame + '-side-contact', 'image': side.name,
                   'sha256': h.digest(side), 'native_tick': tick}
            put(root / (frame + '-side-contact.json'), aux)
            return aux
        observation('observation-000', 0)
        events, summaries = [], []
        for number, (phrase, requested, nrows) in enumerate(zip(h.PHRASES, h.POPULATION[seed][1], h.POPULATION[seed][2], strict=True), 1):
            folder = root / f'command-{number:03d}'; cp = folder / 'command.json'
            rejected = int(seed == 121 and number == 4); completed = requested - rejected
            start_frame = f'observation-{decision_id:03d}'
            command = {'command': {'phrase': phrase}, 'first_event': decision_id,
                       'start_tick': tick, 'start_frame': start_frame, 'family_id': family_id,
                       'split': 'train', 'source_scene_sha256': h.digest(scene)}
            if phrase == 'place':
                prior = root / 'command-002/qualification.json'
                command['initial_hold_evidence'] = {'path': str(prior), 'sha256': h.digest(prior)}
            put(cp, command)
            sources = []
            for k in range(requested):
                frame = f'observation-{decision_id:03d}'; decision_id += 1
                df = root / f'decision-{decision_id:03d}'
                meta = h.load(root / (frame + '.json'))
                decision = {'decision_id': decision_id, 'input_state_tick': tick,
                            'observed_frame_id': frame, 'observed_wrist_sha256': meta['wrist_sha256'],
                            'source_sha256': hashes['rust_camera_teacher.py'], 'arguments': {},
                            'selected_rgbd_support': None}
                if phrase == 'push' and k == 0:
                    sp = root / 'current-push-support.json'
                    put(sp, {'schema': 'lm-selected-rgbd-action-support-v3', 'source_frame': frame,
                             'native_tick': tick, 'source_metadata_sha256': h.digest(root / (frame + '.json')),
                             'source_wrist_sha256': meta['wrist_sha256'], 'depth_sha256': h.digest(root / meta['depth']),
                             'selected_visible_object_pixel_xy': [10, 20], 'sample_center_uv_px': [10.5, 20.5],
                             'frozen_destination_command': {'path': str(cp), 'sha256': h.digest(cp)},
                             'source_sha256': hashes['rust_camera_pixel_support.py'],
                             'motor_action_chosen': False, 'dynamics_advanced': False})
                    decision['selected_rgbd_support'] = {'path': sp.name, 'sha256': h.digest(sp),
                                                        'schema': 'lm-selected-rgbd-action-support-v3'}
                    decision['arguments']['selected_rgbd_support'] = sp.name
                aux_path = root / (frame + '-side-contact.json'); aux = h.load(aux_path)
                decision['observed_aux_frames'] = [{'frame_id': aux['frame_id'],
                    'metadata_sha256': h.digest(aux_path), 'image_sha256': aux['sha256']}]
                put(df / 'decision.json', decision)
                if k >= completed:
                    event = {'decision_id': decision_id, 'status': 'rejected_before_motion',
                             'observed_frame_id': frame, 'tick': tick, 'native_ticks_executed': 0,
                             'error': 'bounded teacher-selected contact offset limited to15mm'}
                else:
                    count = nrows // completed + int(k < nrows % completed)
                    rows = []
                    for _ in range(count):
                        rows.append({'decision_id': decision_id, 'pre': {'tick': tick},
                                     'post': {'tick': tick + 1},
                                     'action': {'ticks': 1, 'joint_targets_rad': [0]*6}})
                        tick += 1
                    tape = df / 'frames.jsonl'; jl(tape, rows)
                    sources.append({'path': str(tape.relative_to(root)), 'sha256': h.digest(tape)})
                    snapshot = put(df / 'after.snapshot04', b'synthetic-after')
                    put(df / 'bounded-plan.json', {'synthetic': True})
                    next_frame = f'observation-{decision_id:03d}'
                    aux = observation(next_frame, tick)
                    event = {'decision_id': decision_id, 'status': 'completed', 'observed_frame_id': frame,
                             'tick': tick, 'next_frame_id': next_frame, 'frames': str(tape.relative_to(root)),
                             'snapshot': str(snapshot.relative_to(root)), 'snapshot_sha256': h.digest(snapshot),
                             'side_observation': aux}
                put(df / 'result.json', event); events.append(event)
            status = 'failed' if phrase == 'push' and seed != 122 else 'success'
            starts = list(range(4, nrows - 49)) if status == 'success' else []
            terminal_frame = events[-2]['next_frame_id'] if rejected else events[-1]['next_frame_id']
            terminal_meta = h.load(root / (terminal_frame + '.json'))
            checks = {'native_tick_geometry_safe': True, 'fresh_lm_terminal_image_confirmed': True,
                      'synthetic_physical_check': status == 'success'}
            q = {'status': status, 'phrase': phrase, 'family_id': family_id, 'split': 'train',
                 'command_sha256': h.digest(cp), 'qualifier_source_sha256': hashes['rust_behavior_collection.py'],
                 'checks': checks, 'attempt_denominator': 1, 'requested_decisions': requested,
                 'executed_decisions': completed, 'rejected_decisions': rejected,
                 'state_action_transitions': nrows, 'source_frames': sources, 'admitted': False,
                 'generic_full_task_force_grade': False, 'calibrated_force_grade': 'unresolved',
                 'terminal_image': {'frame_id': terminal_frame, 'sha256': terminal_meta['wrist_sha256']},
                 'consumer': {'history_steps': 4, 'action_targets': 50, 'complete_target_shape': [50, 6],
                              'starts': starts, 'structurally_compatible_starts': len(starts), 'training_ready_starts': 0}}
            qp = put(folder / 'qualification.json', q)
            if status == 'success':
                export = folder / 'consumer-contract-v1'; samples = export / 'state-target-contract.jsonl'
                jl(samples, [{'synthetic_sample_only': True} for _ in starts])
                put(export / 'contract.json', {'schema': 'rust-lm-live-consumer-contract-v1',
                    'qualification': {'path': str(qp), 'sha256': h.digest(qp)},
                    'command': {'path': str(cp), 'sha256': h.digest(cp)},
                    'source_scene': {'path': str(scene), 'sha256': h.digest(scene)},
                    'samples': {'path': samples.name, 'sha256': h.digest(samples)},
                    'history_steps': 4, 'action_targets': 50, 'structural_full50_starts': len(starts),
                    'training_ready_starts': 0, 'admitted': False, 'review_pngs_used': False,
                    'weights_or_normalization_changed': False, 'previous_commands': 'actual prior commands only'})
            summaries.append({'command': number, 'phrase': phrase, 'producer_physical_status': status,
                              'qualification': pin(qp), 'requested_decisions': requested,
                              'executed_decisions': completed, 'rejected_decisions': rejected,
                              'real_transitions': nrows, 'structural_starts': len(starts), 'checks': checks})
        journal = root / 'teacher-events.jsonl'; jl(journal, events)
        copied = out / (root.name + '-prefix.jsonl'); copied.write_bytes(journal.read_bytes())
        worlds.append({'root': root.name, 'family_id': family_id, 'split': 'train',
                       'cutoff_event_count': len(events), 'commands': summaries,
                       'immutable_copied_event_prefix': pin(copied), 'inventory': []})
        cutoff = h.CUTOFFS[seed]
        boundaries.append({'root': root.name, 'decision': cutoff, 'first_subsequent_decision': cutoff + 1,
                           'observation': f'observation-{cutoff:03d}', 'tick': events[cutoff-1]['tick']})
    disclosures = []
    objects = {
        'batch007-shared-context-exposure-001.json': {'nonuse_software_provable': False,
            'exposure_tool_id': h.EXPOSURE_TOOL, 'at_exposure_completed_boundaries': boundaries},
        'batch007-place-setup-disclosure-001.json': {'failed_tool_id': h.SETUP_JOB,
            'reconciliation_tool_id': h.ABSENCE_JOB, 'dynamics_advanced': False,
            'existing_trajectory_modified': False, 'invalid_lm_object_boxes': [[], [], [], []]},
        'seed-120/pose-exposure-disclosure-002.json': {'nonuse_software_provable': False,
            'tool_command_id': h.EXPOSURE_TOOL, 'boundary': 'observation-018'},
        'seed-123/place-destination-selection-limitation-001.json': {'command': 'command-003',
            'frame': 'observation-023', 'destination_replaced': False},
    }
    for name, obj in objects.items():
        original = put(base / name, obj); copy = out / name.replace('/', '--'); copy.write_bytes(original.read_bytes())
        disclosures.append({'original': pin(original), 'immutable_copy': pin(copy)})
    receipts = []
    for name, code in ((h.SETUP_JOB, 1), (h.ABSENCE_JOB, 0), (h.REFUSAL_JOB, 1)):
        path = put(out / (name + '.txt'), b'synthetic-exact-stdout')
        receipts.append({'actual_tool_terminal_return': {'job_id': name, 'exit_code': code},
                         'exact_copied_stdout': pin(path)})
    for entry in worlds:
        root = base / entry['root']
        entry['inventory'] = [pin(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'teacher-events.jsonl']
    fixture.packet = {'schema': h.SCHEMA, 'original_prospective_freeze': pin(fixture.freeze),
                      'source_head': h.SOURCE, 'native': pin(native), 'control_sources': controls,
                      'worlds': worlds, 'exact_terminal_receipts': receipts,
                      'batch007_physical_totals': {'command_attempts': 16, 'producer_physical_successes': 13,
                          'failed': 3, 'unresolved': 0, 'physical_success_transitions': 1144,
                          'structural_starts': 456, 'training_ready_starts': 0,
                          'physical_successes_by_command': {'grasp': 4, 'push': 1, 'view': 4, 'place': 4}},
                      'teacher_provenance': {'exposure_tool_id': h.EXPOSURE_TOOL,
                          'per_world_first_subsequent_decision': {f'seed-{s}': c+1 for s, c in h.CUTOFFS.items()},
                          'independent_qualified_success_increment_claimed': 0, 'exposure_disclosures': disclosures}}
    fixture.seal()
    return fixture


def test_complete_population_is_preparation_not_qualification(packet):
    before = {p: h.digest(p) for p in packet.base.rglob('*') if p.is_file()}
    report = packet.prepare()
    assert report['counts'] == {'worlds': 4, 'attempts': 16, 'events': 152, 'completed_events': 151,
        'zero_tick_refusals': 1, 'producer_physical_successes': 13, 'physical_failures': 3,
        'physical_success_rows': 1144, 'structural_starts': 456}
    assert report['qualified_useful_successes'] == 'UNASSESSED_NOT_COMPUTED'
    assert report['admitted'] is False and report['training_ready_starts'] == 0
    assert report['native_replay_performed'] is False
    assert before == {p: h.digest(p) for p in packet.base.rglob('*') if p.is_file()}
    text = json.dumps(report)
    assert 'joint_targets_rad' not in text and 'body_poses' not in text
    assert 'selected_visible_object_pixel_xy' not in text
    assert len(report['disclosures']) == 4
    assert all(w['all_v3_support_bindings'] for w in report['worlds'])
    assert all(w['ordered_commands'][2]['producer_hold_ancestry_only'] for w in report['worlds'])


def test_zero_tick_refusal_is_retained_without_invented_tape(packet):
    world = packet.prepare()['worlds'][1]
    event = world['ordered_events'][-1]
    assert event['kind'] == 'rejected_before_motion'
    assert event['frames'] is event['snapshot_after'] is event['bounded_source_plan'] is None
    assert event['start_tick'] == event['end_tick']
    assert event['safe_snapshot_before'] == world['ordered_events'][-2]['snapshot_after']
    command = world['ordered_commands'][-1]
    assert (command['requested_decisions'], command['executed_decisions'], command['rejected_decisions']) == (3, 2, 1)
    assert command['consumer_contract'] is None


def test_three_failures_short_place_and_limitations_preserved(packet):
    report = packet.prepare()
    commands = [c for w in report['worlds'] for c in w['ordered_commands']]
    assert sum(c['producer_physical_status'] == 'failed' for c in commands) == 3
    short = report['worlds'][3]['ordered_commands'][2]
    assert short['real_rows'] == 52 and short['structural_starts'] == 0
    assert 'SEED123_PLACE_JAW_DESTINATION_NOT_CLEAN_USEFUL' in report['limitations']
    assert 'SHARED_CONTEXT_EXPOSURE_NONUSE_UNPROVABLE_ALL_FOUR_AFTER_CUTOFF' in report['limitations']


@pytest.mark.parametrize('kind', ['missing', 'extra', 'duplicate', 'wrong'])
def test_world_population_mutation(packet, kind):
    worlds = packet.packet['worlds']
    if kind == 'missing': worlds.pop()
    elif kind == 'extra': worlds.append(dict(worlds[0]))
    elif kind == 'duplicate': worlds[1] = dict(worlds[0])
    else: worlds[0]['root'] = 'seed-999'
    with pytest.raises(ValueError): packet.prepare()


@pytest.mark.parametrize('kind', ['missing', 'extra', 'duplicate', 'wrong'])
def test_command_population_mutation(packet, kind):
    commands = packet.entry(120)['commands']
    if kind == 'missing': commands.pop()
    elif kind == 'extra': commands.append(dict(commands[0]))
    elif kind == 'duplicate': commands[1] = dict(commands[0])
    else: commands[0]['phrase'] = 'hold'
    with pytest.raises(ValueError): packet.prepare()


@pytest.mark.parametrize('kind', ['missing', 'extra', 'duplicate', 'wrong', 'skipped_negative', 'later_suffix'])
def test_event_population_mutation(packet, kind):
    root = packet.root(121); entry = packet.entry(121)
    copied = Path(entry['immutable_copied_event_prefix']['path']); events = list(h.lines(copied))
    if kind in ('missing', 'skipped_negative'): events.pop()
    elif kind == 'extra': events.append(dict(events[-1]))
    elif kind == 'duplicate': events[-1] = dict(events[-2])
    elif kind == 'wrong': events[-1]['decision_id'] = 999
    else:
        jl(root / 'teacher-events.jsonl', events + [dict(events[-1])])
        with pytest.raises(ValueError): packet.prepare()
        return
    jl(copied, events); jl(root / 'teacher-events.jsonl', events); entry['cutoff_event_count'] = len(events)
    with pytest.raises(ValueError): packet.prepare()


@pytest.mark.parametrize('kind', ['missing_file', 'extra_file', 'duplicate_pin', 'changed_pin', 'traversal', 'symlink'])
def test_integrity_and_path_fail_closed(packet, tmp_path, kind):
    root = packet.root(120); entry = packet.entry(120)
    if kind == 'missing_file': (root / 'decision-001/bounded-plan.json').unlink()
    elif kind == 'extra_file': put(root / 'hidden-negative.json', {})
    elif kind == 'duplicate_pin': entry['inventory'].append(dict(entry['inventory'][0]))
    elif kind == 'changed_pin':
        entry['inventory'][0]['sha256'] = '0'*64
        put(packet.inventory, packet.packet)
        with pytest.raises(ValueError):
            h.prepare_handoff(packet.inventory, packet.freeze, expected_inventory_sha256=h.digest(packet.inventory),
                              expected_freeze_sha256=h.digest(packet.freeze))
        return
    elif kind == 'traversal': entry['inventory'][0]['path'] = str(root / '..' / 'seed-120' / Path(entry['inventory'][0]['path']).name)
    else:
        target = root / 'decision-001/bounded-plan.json'; outside = put(tmp_path / 'outside.json', target.read_bytes())
        target.unlink(); target.symlink_to(outside)
    with pytest.raises(ValueError): packet.prepare()


@pytest.mark.parametrize('kind', ['nonzero_refusal', 'invented_refusal_tape', 'failed_export', 'support_link',
                                 'support_argument', 'source_link', 'false_admission', 'false_readiness',
                                 'missing_disclosure', 'duplicate_disclosure', 'false_nonuse', 'wrong_cutoff',
                                 'missing_absence_receipt', 'held_ancestry', 'wrong_source_frames',
                                 'alternate_failed_export', 'scene_source_traversal', 'wrong_auxiliary',
                                 'wrong_refusal_reason', 'wrong_tape_tick', 'invented_snapshot_link'])
def test_semantic_fail_closed(packet, kind):
    if kind == 'nonzero_refusal':
        root = packet.root(121); path = root / 'decision-034/result.json'; event = h.load(path)
        event['native_ticks_executed'] = 1; put(path, event)
        events = list(h.lines(root / 'teacher-events.jsonl')); events[-1] = event
        jl(root / 'teacher-events.jsonl', events); jl(Path(packet.entry(121)['immutable_copied_event_prefix']['path']), events)
    elif kind == 'invented_refusal_tape': put(packet.root(121) / 'decision-034/frames.jsonl', b'{}\n')
    elif kind == 'failed_export': put(packet.root(120) / 'command-004/consumer-contract-v1/contract.json', {})
    elif kind == 'support_link':
        packet.edit('seed-122/current-push-support.json', frozen_destination_command={
            'path': str(packet.root(120) / 'command-004/command.json'),
            'sha256': h.digest(packet.root(120) / 'command-004/command.json')})
    elif kind == 'support_argument':
        path = packet.root(122) / 'decision-032/decision.json'; obj = h.load(path)
        obj['arguments']['selected_rgbd_support'] = '../seed-120/current-push-support.json'; put(path, obj)
    elif kind == 'source_link': packet.edit('seed-122/command-004/qualification.json', qualifier_source_sha256='0'*64)
    elif kind == 'false_admission': packet.packet['admitted'] = True
    elif kind == 'false_readiness': packet.packet['training_ready_starts'] = 1
    elif kind == 'missing_disclosure': packet.packet['teacher_provenance']['exposure_disclosures'].pop()
    elif kind == 'duplicate_disclosure':
        x = packet.packet['teacher_provenance']['exposure_disclosures']; x[1] = dict(x[0])
    elif kind == 'false_nonuse': packet.edit('batch007-shared-context-exposure-001.json', nonuse_software_provable=True)
    elif kind == 'wrong_cutoff': packet.packet['teacher_provenance']['per_world_first_subsequent_decision']['seed-122'] = 1
    elif kind == 'missing_absence_receipt': packet.packet['exact_terminal_receipts'].pop(1)
    elif kind == 'held_ancestry': packet.edit('seed-122/command-003/command.json', initial_hold_evidence=None)
    elif kind == 'alternate_failed_export': put(packet.root(120) / 'command-004/consumer-contract-v9/positive.json', {})
    elif kind == 'scene_source_traversal': packet.edit('seed-120/scene.json', scene_xml_path=str(packet.root(120) / '..' / 'seed-120/model.xml'))
    elif kind == 'wrong_auxiliary':
        path = packet.root(122) / 'decision-032/decision.json'; obj = h.load(path)
        obj['observed_aux_frames'][0]['metadata_sha256'] = '0'*64; put(path, obj)
    elif kind == 'wrong_refusal_reason':
        root = packet.root(121); path = root / 'decision-034/result.json'; event = h.load(path)
        event['error'] = 'some unsupported guard'; put(path, event)
        events = list(h.lines(root / 'teacher-events.jsonl')); events[-1] = event
        jl(root / 'teacher-events.jsonl', events); jl(Path(packet.entry(121)['immutable_copied_event_prefix']['path']), events)
    elif kind == 'wrong_tape_tick':
        path = packet.root(120) / 'decision-001/frames.jsonl'; rows = list(h.lines(path))
        rows[0]['post']['tick'] = 999; jl(path, rows)
    elif kind == 'invented_snapshot_link':
        root = packet.root(120); events = list(h.lines(root / 'teacher-events.jsonl'))
        events[0]['snapshot'] = 'initial.snapshot04'; events[0]['snapshot_sha256'] = h.digest(root / 'initial.snapshot04')
        put(root / 'decision-001/result.json', events[0]); jl(root / 'teacher-events.jsonl', events)
        jl(Path(packet.entry(120)['immutable_copied_event_prefix']['path']), events)
    else: packet.edit('seed-122/command-004/qualification.json', source_frames=[])
    with pytest.raises(ValueError): packet.prepare()


def test_default_trusted_hashes_reject_synthetic_packet(packet):
    with pytest.raises(ValueError, match='trusted caller pin'):
        h.prepare_handoff(packet.inventory, packet.freeze)


def test_module_import_is_stdlib_only_and_does_not_import_native():
    source = Path(h.__file__).read_text(); tree = ast.parse(source)
    imports = [n.module.split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    imports += [a.name.split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert set(imports) <= {'__future__', 'argparse', 'collections', 'hashlib', 'json', 'pathlib', 're'}
    result = subprocess.run([sys.executable, '-c',
        "import sys; from so101 import rust_behavior_handoff; "
        "assert not any(k in sys.modules for k in ('legophys','mujoco','numpy','torch','so101.rust_behavior_validation','so101.rust_behavior_collection'))"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


# Parent RED proof, incorporated in the existing allocated test file.
@pytest.mark.parametrize('location', ['freeze', 'journal_prefix', 'disclosure_original', 'disclosure_copy'])
def test_unknown_pin_metadata_cannot_escape_pointer_only_output(packet, location):
    marker = 'SYNTHETIC_NONPUBLIC_METADATA_MUST_NOT_BE_EMITTED'
    if location == 'freeze':
        target = packet.packet['original_prospective_freeze']
    elif location == 'journal_prefix':
        target = packet.entry(120)['immutable_copied_event_prefix']
    elif location == 'disclosure_original':
        target = packet.packet['teacher_provenance']['exposure_disclosures'][0]['original']
    else:
        target = packet.packet['teacher_provenance']['exposure_disclosures'][0]['immutable_copy']
    target['unexpected_nonpublic_metadata'] = marker
    try:
        plan = packet.prepare()
    except ValueError:
        return
    assert marker not in json.dumps(plan), 'Preparation copied non-allowlisted metadata into its public report'


@pytest.mark.parametrize('location', ['header', 'world', 'command', 'provenance', 'source_pin', 'native_pin'])
def test_other_unknown_metadata_not_copied(packet, location):
    marker = 'SYNTHETIC_NONPUBLIC_OTHER_METADATA'
    target = {'header': packet.packet, 'world': packet.entry(120),
              'command': packet.entry(120)['commands'][0],
              'provenance': packet.packet['teacher_provenance'],
              'source_pin': packet.packet['control_sources'][0], 'native_pin': packet.packet['native']}[location]
    target['unknown_nested'] = {'nonpublic': marker}
    try:
        result = packet.prepare()
    except ValueError:
        return
    assert marker not in json.dumps(result)


@pytest.fixture
def provider_packet(packet, tmp_path, monkeypatch):
    """Five truly absent SYNTHETIC logical files; production allowlist not changed.

    This test-only path profile avoids creating/renaming any real peer checkout.
    Counterparts are ordinary text/binary fixture bytes, never imported/loaded.
    """
    providers = tmp_path / 'providers'; providers.mkdir()
    missing = tmp_path / 'missing-peer-checkout'
    pairs = []
    for item in [*packet.packet['control_sources'], packet.packet['native']]:
        original = Path(item['path'])
        actual = put(providers / original.name, original.read_bytes())
        logical = missing / original.name
        item['path'] = str(logical)
        pairs.append((str(logical), str(actual)))
    monkeypatch.setattr(h, 'HISTORICAL_FILES', frozenset(a for a, _ in pairs))
    packet.seal()
    return packet, pairs, providers


def test_production_provider_allowlist_exactly_five_files():
    assert h.HISTORICAL_FILES == frozenset(
        ['/workspace/lego-data-scale/src/so101/' + name for name in h.CONTROL_NAMES]
        + ['/workspace/lego-data-scale/.venv/lib/python3.12/site-packages/legophys/_native.cpython-312-aarch64-linux-gnu.so'])


def test_missing_logical_files_explicit_exact_providers_work(provider_packet):
    packet, pairs, providers = provider_packet
    assert all(not Path(logical).exists() for logical, _ in pairs)
    before = packet.inventory.read_bytes()
    result = packet.prepare(file_providers=pairs, provider_roots=[providers])
    assert packet.inventory.read_bytes() == before
    provenance = result['file_provider_provenance']
    assert len(provenance) == 5
    assert {x['logical_pin']['path'] for x in provenance} == {x[0] for x in pairs}
    assert {x['verified_counterpart']['path'] for x in provenance} == {x[1] for x in pairs}
    for item in provenance:
        assert set(item['logical_pin']) == set(item['verified_counterpart']) == {'path', 'bytes', 'sha256'}
        assert item['logical_pin']['sha256'] == item['verified_counterpart']['sha256']
        assert item['method'] == 'ORDINARY_FILE_SIZE_SHA256_ONLY_NO_LOAD'
    assert result['counts']['events'] == 152 and result['qualified_useful_successes'] == 'UNASSESSED_NOT_COMPUTED'
    assert result['admitted'] is False and result['training_ready_starts'] == 0


def test_missing_logical_files_no_silent_fallback(provider_packet):
    packet, _, providers = provider_packet
    with pytest.raises(ValueError):
        packet.prepare(provider_roots=[providers])


@pytest.mark.parametrize('kind', ['wrong_hash', 'wrong_size', 'no_roots', 'escape', 'symlink',
                                 'counterpart_traversal', 'logical_traversal', 'duplicate',
                                 'unknown', 'world', 'support', 'unlisted', 'extra_pair_field'])
def test_provider_rejections(provider_packet, tmp_path, kind):
    packet, pairs, providers = provider_packet
    pairs = list(pairs); roots = [providers]
    logical, actual = pairs[0]; actual = Path(actual)
    if kind == 'wrong_hash': actual.write_bytes(b'X' * actual.stat().st_size)
    elif kind == 'wrong_size': actual.write_bytes(actual.read_bytes() + b'extra')
    elif kind == 'no_roots': roots = []
    elif kind == 'escape': pairs[0] = (logical, str(put(tmp_path / 'outside-provider.bin', actual.read_bytes())))
    elif kind == 'symlink':
        link = providers / 'link'; link.symlink_to(actual); pairs[0] = (logical, str(link))
    elif kind == 'counterpart_traversal': pairs[0] = (logical, str(providers / '..' / providers.name / actual.name))
    elif kind == 'logical_traversal': pairs[0] = (str(Path(logical).parent / '..' / Path(logical).parent.name / Path(logical).name), str(actual))
    elif kind == 'duplicate': pairs.append(pairs[0])
    elif kind == 'unknown': pairs[0] = (str(packet.base / 'unknown-code.py'), str(actual))
    elif kind == 'world': pairs[0] = (str(packet.root(120) / 'scene.json'), str(actual))
    elif kind == 'support': pairs[0] = (str(packet.root(120) / 'current-push-support.json'), str(actual))
    elif kind == 'unlisted': packet.packet['control_sources'].pop(0)
    else: pairs[0] = (logical, str(actual), {'unexpected_metadata': 'not permitted'})
    with pytest.raises(ValueError):
        packet.prepare(file_providers=pairs, provider_roots=roots)


def test_counterpart_changed_during_preparation_fails(provider_packet, monkeypatch):
    packet, pairs, providers = provider_packet
    original = h._provenance
    def corrupt_after_reads(*args, **kwargs):
        result = original(*args, **kwargs)
        p = Path(pairs[0][1]); p.write_bytes(b'X' * p.stat().st_size)
        return result
    monkeypatch.setattr(h, '_provenance', corrupt_after_reads)
    with pytest.raises(ValueError, match='input changed'):
        packet.prepare(file_providers=pairs, provider_roots=[providers])


def test_cli_duplicate_provider_rejected_before_preparation(packet, monkeypatch):
    logical = sorted(h.HISTORICAL_FILES)[0]
    pair = logical + '=' + str(packet.base / 'native-bytes.bin')
    monkeypatch.setattr(sys, 'argv', ['adapter', '--inventory', str(packet.inventory), '--freeze', str(packet.freeze),
        '--file-provider', pair, '--file-provider', pair, '--output', str(packet.base.parent / 'output.json')])
    def forbidden(*args, **kwargs):
        raise AssertionError('duplicate CLI mapping reached preparation')
    monkeypatch.setattr(h, 'prepare_handoff', forbidden)
    with pytest.raises(ValueError, match='duplicate logical CLI'):
        h.main()


def test_provider_mapping_never_satisfies_geometry_links(provider_packet):
    packet, pairs, providers = provider_packet
    pins = h.Pins([packet.base], file_providers=pairs, provider_roots=[providers],
                  historical_pins=[packet.packet['native'], *packet.packet['control_sources']])
    with pytest.raises(ValueError, match='geometry'):
        pins.sha_ref(pairs[0][0], h.digest(pairs[0][1]))
