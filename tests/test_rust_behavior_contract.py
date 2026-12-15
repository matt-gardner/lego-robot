"""Pure ordinary-file content fixtures, never native/renderer imports or calls."""
import ast
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest
from so101 import rust_behavior_contract as c


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, allow_nan=False) + '\n')
    return path


def jl(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(x, sort_keys=True, allow_nan=False) + '\n' for x in values))


def pin(path):
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': c.digest(path)}


class Fixture:
    def __init__(self, root, count=56, status='success'):
        self.root, self.count, self.status = root, count, status
        self.folder = root / 'command-001'; self.export = self.folder / 'consumer-contract-v1'
        self.cp = self.folder / 'command.json'; self.qp = self.folder / 'qualification.json'
        self.scene_path = root / 'scene.json'; self.tape = root / 'decision-001/frames.jsonl'
        self.contract_path = self.export / 'contract.json'; self.samples_path = self.export / 'state-target-contract.jsonl'
        def state(i):
            # Measured joints intentionally DIFFER from prior commanded targets.
            return {'tick': i, 'time_s': i*.1, 'joint_positions_rad': [.001*i]*6,
                    'portable_synthetic_state': [i*.03, i*.02]}
        self.rows = [{'decision_id': 1, 'dt_s': .1, 'pre': state(i), 'post': state(i+1),
                      'action': {'kind': 'joint_position_target', 'units': 'radian', 'ticks': 1,
                                 'joint_targets_rad': [.01*i + j*.001 for j in range(6)]}}
                     for i in range(count)]
        self.scene = {'family_id': 'synthetic-family', 'frozen_family_split': 'train'}
        self.command = {'family_id': 'synthetic-family', 'split': 'train', 'first_event': 0, 'start_tick': 0,
                        'command': {'scene_id': 'synthetic-family', 'phrase': 'grasp', 'command_id': 'synthetic'}}
        self.starts = list(range(4, count-49)) if status == 'success' else []
        self.consumer = {'history_steps': 4, 'action_targets': 50, 'complete_target_shape': [50, 6],
                         'starts': self.starts, 'structurally_compatible_starts': len(self.starts),
                         'training_ready_starts': 0, 'pending': list(c.PENDING)}
        self.q = {'family_id': 'synthetic-family', 'split': 'train', 'phrase': 'grasp', 'admitted': False,
                  'status': status, 'executed_decisions': 1, 'requested_decisions': 1, 'rejected_decisions': 0,
                  'state_action_transitions': count, 'consumer': self.consumer}
        self.samples = []
        for index in self.starts:
            self.samples.append({'history': [
                {'state': copy.deepcopy(self.rows[k]['pre']),
                 'previous_command_rad': list(self.rows[k-1]['action']['joint_targets_rad']),
                 'source_row': k, 'previous_command_source_row': k-1} for k in range(index-3,index+1)],
                'action_targets_rad': [list(r['action']['joint_targets_rad']) for r in self.rows[index:index+50]],
                'target_source_rows': list(range(index,index+50)), 'render_input': c.RENDER_INPUT,
                'normalized': False, 'training_ready': False, 'command': copy.deepcopy(self.command['command']),
                'family_id': 'synthetic-family', 'split': 'train'})
        self.contract = {'schema': 'rust-lm-live-consumer-contract-v1', 'history_steps': 4, 'action_targets': 50,
                         'structural_full50_starts': len(self.starts), 'training_ready_starts': 0,
                         'admitted': False, 'review_pngs_used': False, 'weights_or_normalization_changed': False,
                         'previous_commands': 'actual prior commands only'}
        self.refresh()

    def refresh(self):
        put(self.scene_path, self.scene)
        self.command['source_scene_sha256'] = c.digest(self.scene_path); put(self.cp, self.command)
        jl(self.tape, self.rows)
        self.q['command_sha256'] = c.digest(self.cp)
        self.q['source_frames'] = [{'path': str(self.tape.relative_to(self.root)), 'sha256': c.digest(self.tape)}]
        put(self.qp, self.q)
        if self.status == 'success':
            jl(self.samples_path, self.samples)
            self.contract.update(qualification={'path': str(self.qp), 'sha256': c.digest(self.qp)},
                command={'path': str(self.cp), 'sha256': c.digest(self.cp)},
                source_scene={'path': str(self.scene_path), 'sha256': c.digest(self.scene_path)},
                samples={'path': self.samples_path.name, 'sha256': c.digest(self.samples_path)})
            put(self.contract_path, self.contract)
        self.binding = {'command': pin(self.cp), 'qualification': pin(self.qp), 'frames': [pin(self.tape)],
                        'scene': pin(self.scene_path), 'contract': pin(self.contract_path) if self.status == 'success' else None,
                        'samples': pin(self.samples_path) if self.status == 'success' else None}

    def check(self):
        self.refresh()
        return c.check_command(self.root, self.binding)


@pytest.fixture
def fixture(tmp_path):
    return Fixture(tmp_path / 'inputs')


def test_exact_history_full50_and_inputs_unchanged(fixture):
    before = {p: c.digest(p) for p in fixture.root.rglob('*') if p.is_file()}
    result = c.check_command(fixture.root, fixture.binding)
    assert result['structural_starts'] == 3 and result['source_rows'] == 56
    assert result['verified_history_contexts'] == 12 and result['verified_target_vectors'] == 150
    assert result['qualified_useful_successes'] == 'UNASSESSED_NOT_COMPUTED'
    assert result['admitted'] is False and result['training_ready_starts'] == 0
    assert before == {p: c.digest(p) for p in fixture.root.rglob('*') if p.is_file()}
    output = json.dumps(result)
    assert 'joint_positions_rad' not in output and 'joint_targets_rad' not in output
    assert 'portable_synthetic_state' not in output and 'previous_command_rad' not in output
    assert 'action_targets_rad' not in output


@pytest.mark.parametrize('status', ['failed', 'unresolved'])
def test_nonpositive_rows_auditable_no_export(tmp_path, status):
    fixture = Fixture(tmp_path / 'inputs', status=status)
    result = fixture.check()
    assert result['source_rows'] == 56 and result['structural_starts'] == 0
    assert result['contract'] is result['samples'] is None
    put(fixture.export / 'contract.json', {})
    with pytest.raises(c.ContentError, match='NONPOSITIVE_EXPORT'): fixture.check()


def test_nonpositive_unmanifested_sample_export_rejected(tmp_path):
    fixture = Fixture(tmp_path / 'inputs', status='failed')
    jl(fixture.export / 'state-target-contract.jsonl', [{'not_a_valid_export': True}])
    with pytest.raises(c.ContentError, match='NONPOSITIVE_EXPORT'): fixture.check()


def test_short_place_zero_starts_valid_empty_file(tmp_path):
    fixture = Fixture(tmp_path / 'inputs', count=52)
    fixture.command['command']['phrase'] = fixture.q['phrase'] = 'place'
    result = fixture.check()
    assert result['structural_starts'] == 0 and result['source_rows'] == 52
    assert fixture.samples_path.read_bytes() == b''


@pytest.mark.parametrize('kind', ['missing_sample', 'extra_sample', 'duplicate_sample', 'reorder_samples',
    'missing_start', 'extra_start', 'duplicate_start', 'reorder_starts', 'history_missing', 'history_extra',
    'history_index', 'previous_index', 'previous_value', 'measured_q', 'state_changed',
    'target_short', 'target_extra', 'target_padding', 'target_index', 'target_duplicate_index',
    'target_reorder', 'target_wrongshape', 'target_bool', 'normalization', 'target_value',
    'frozen_command', 'split', 'normalized_flag', 'training_flag', 'metadata_leak', 'history_metadata'])
def test_sample_and_start_corruptions_rejected(fixture, kind):
    sample = fixture.samples[0]
    if kind == 'missing_sample': fixture.samples.pop()
    elif kind == 'extra_sample': fixture.samples.append(copy.deepcopy(sample))
    elif kind == 'duplicate_sample': fixture.samples[1] = copy.deepcopy(sample)
    elif kind == 'reorder_samples': fixture.samples.reverse()
    elif kind == 'missing_start': fixture.consumer['starts'] = fixture.starts[:-1]
    elif kind == 'extra_start': fixture.consumer['starts'] = fixture.starts + [7]
    elif kind == 'duplicate_start': fixture.consumer['starts'] = [4,4,6]
    elif kind == 'reorder_starts': fixture.consumer['starts'] = list(reversed(fixture.starts))
    elif kind == 'history_missing': sample['history'].pop()
    elif kind == 'history_extra': sample['history'].append(copy.deepcopy(sample['history'][0]))
    elif kind == 'history_index': sample['history'][0]['source_row'] += 1
    elif kind == 'previous_index': sample['history'][0]['previous_command_source_row'] = -1
    elif kind == 'previous_value': sample['history'][0]['previous_command_rad'][0] += .2
    elif kind == 'measured_q': sample['history'][0]['previous_command_rad'] = sample['history'][0]['state']['joint_positions_rad']
    elif kind == 'state_changed': sample['history'][0]['state']['tick'] += 1
    elif kind == 'target_short': sample['action_targets_rad'].pop()
    elif kind == 'target_extra': sample['action_targets_rad'].append([0.]*6)
    elif kind == 'target_padding': sample['action_targets_rad'][-1] = list(sample['action_targets_rad'][-2])
    elif kind == 'target_index': sample['target_source_rows'][0] -= 1
    elif kind == 'target_duplicate_index': sample['target_source_rows'][1] = sample['target_source_rows'][0]
    elif kind == 'target_reorder': sample['target_source_rows'].reverse()
    elif kind == 'target_wrongshape': sample['action_targets_rad'][0] = [1.]*5
    elif kind == 'target_bool': sample['action_targets_rad'][0][0] = True
    elif kind == 'normalization': sample['action_targets_rad'] = [[v/2 for v in x] for x in sample['action_targets_rad']]
    elif kind == 'target_value': sample['action_targets_rad'][0][0] += .2
    elif kind == 'frozen_command': sample['command']['command_id'] = 'stale-command'
    elif kind == 'split': sample['split'] = 'validation'
    elif kind == 'normalized_flag': sample['normalized'] = True
    elif kind == 'training_flag': sample['training_ready'] = True
    elif kind == 'metadata_leak': sample['unknown_private_metadata'] = 'SYNTHETIC_SECRET_MARKER'
    else: sample['history'][0]['unknown_private_metadata'] = 'SYNTHETIC_SECRET_MARKER'
    with pytest.raises(c.ContentError) as error: fixture.check()
    assert 'SYNTHETIC_SECRET_MARKER' not in str(error.value)
    assert 'joint_targets_rad' not in str(error.value)


@pytest.mark.parametrize('kind', ['missing_row', 'extra_row', 'duplicate_row', 'reorder_rows', 'pre_discontinuous',
    'bad_units', 'bad_ticks', 'bad_time', 'bad_action_shape', 'stale_command', 'bad_split', 'bad_sourceindex'])
def test_source_corruptions_rejected(fixture, kind):
    if kind == 'missing_row': fixture.rows.pop()
    elif kind == 'extra_row': fixture.rows.append(copy.deepcopy(fixture.rows[-1]))
    elif kind == 'duplicate_row': fixture.rows[1] = copy.deepcopy(fixture.rows[0])
    elif kind == 'reorder_rows': fixture.rows.reverse()
    elif kind == 'pre_discontinuous': fixture.rows[2]['pre']['portable_synthetic_state'][0] += .2
    elif kind == 'bad_units': fixture.rows[0]['action']['units'] = 'normalized'
    elif kind == 'bad_ticks': fixture.rows[0]['post']['tick'] += 1
    elif kind == 'bad_time': fixture.rows[0]['post']['time_s'] += .1
    elif kind == 'bad_action_shape': fixture.rows[0]['action']['joint_targets_rad'].pop()
    elif kind == 'stale_command': fixture.command['start_tick'] = 1
    elif kind == 'bad_split': fixture.command['split'] = 'validation'
    else: fixture.rows[0]['decision_id'] = 2
    with pytest.raises(c.ContentError): fixture.check()


@pytest.mark.parametrize('where', ['sample', 'source'])
@pytest.mark.parametrize('text', ['NaN', 'Infinity', '-Infinity', '1e999'])
def test_nonfinite_values_reject_without_value_leak(fixture, where, text):
    path = fixture.samples_path if where == 'sample' else fixture.tape
    raw = path.read_text(); raw = raw.replace('0.04', text, 1) if where == 'sample' else raw.replace('0.0', text, 1)
    assert text in raw; path.write_text(raw)
    if where == 'sample':
        fixture.binding['samples'] = pin(path)
        fixture.contract['samples']['sha256'] = c.digest(path)
    else:
        fixture.binding['frames'] = [pin(path)]
        fixture.q['source_frames'][0]['sha256'] = c.digest(path); put(fixture.qp, fixture.q)
        fixture.binding['qualification'] = pin(fixture.qp)
        fixture.contract['qualification']['sha256'] = c.digest(fixture.qp)
    put(fixture.contract_path, fixture.contract); fixture.binding['contract'] = pin(fixture.contract_path)
    with pytest.raises(c.ContentError) as error: c.check_command(fixture.root, fixture.binding)
    assert text not in str(error.value)


@pytest.mark.parametrize('kind', ['changed_hash', 'traversal', 'symlink', 'pin_metadata', 'binding_metadata',
                                 'duplicate_tape', 'missing_tape', 'extra_tape'])
def test_binding_integrity_rejects(fixture, tmp_path, kind):
    binding = copy.deepcopy(fixture.binding)
    if kind == 'changed_hash': binding['samples']['sha256'] = '0'*64
    elif kind == 'traversal': binding['samples']['path'] = str(fixture.export / '..' / fixture.export.name / fixture.samples_path.name)
    elif kind == 'symlink':
        outside = tmp_path / 'outside.jsonl'; outside.write_bytes(fixture.samples_path.read_bytes())
        fixture.samples_path.unlink(); fixture.samples_path.symlink_to(outside)
    elif kind == 'pin_metadata': binding['samples']['unknown_secret'] = 'SYNTHETIC_SECRET_MARKER'
    elif kind == 'binding_metadata': binding['unknown_secret'] = {'private': 'SYNTHETIC_SECRET_MARKER'}
    elif kind == 'duplicate_tape': binding['frames'].append(copy.deepcopy(binding['frames'][0]))
    elif kind == 'missing_tape': binding['frames'] = []
    else:
        extra = fixture.root / 'decision-002/frames.jsonl'; jl(extra, fixture.rows)
        binding['frames'].append(pin(extra))
    with pytest.raises(c.ContentError) as error: c.check_command(fixture.root, binding)
    assert 'SYNTHETIC_SECRET_MARKER' not in str(error.value)


def test_stdlib_only_import_and_no_native_modules():
    tree = ast.parse(Path(c.__file__).read_text())
    imports = [n.module.split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    imports += [a.name.split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert set(imports) <= {'__future__', 'argparse', 'hashlib', 'json', 'math', 'pathlib'}
    result = subprocess.run([sys.executable, '-c',
        "import sys; from so101 import rust_behavior_contract; "
        "assert not any(k in sys.modules for k in ('legophys','mujoco','numpy','torch','so101.rust_behavior_collection','so101.rust_behavior_validation','so101.rust_behavior_handoff'))"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('kind', ['exact', 'reorder', 'discontinuous'])
def test_multiple_tapes_keep_exact_source_order_and_continuity(fixture, kind):
    first, second = fixture.rows[:28], copy.deepcopy(fixture.rows[28:])
    for row in second: row['decision_id'] = 2
    if kind == 'discontinuous': second[0]['pre']['portable_synthetic_state'][0] += .25
    other = fixture.root / 'decision-002/frames.jsonl'
    jl(fixture.tape, first); jl(other, second)
    ordered = [fixture.tape, other] if kind != 'reorder' else [other, fixture.tape]
    fixture.q.update(executed_decisions=2, requested_decisions=2,
        source_frames=[{'path': p.relative_to(fixture.root).as_posix(), 'sha256': c.digest(p)} for p in ordered])
    put(fixture.qp, fixture.q)
    fixture.contract['qualification']['sha256'] = c.digest(fixture.qp); put(fixture.contract_path, fixture.contract)
    fixture.binding.update(frames=[pin(p) for p in ordered], qualification=pin(fixture.qp), contract=pin(fixture.contract_path))
    if kind == 'exact':
        report = c.check_command(fixture.root, fixture.binding)
        assert report['source_tapes'] == 2 and report['source_rows'] == 56
    else:
        with pytest.raises(c.ContentError): c.check_command(fixture.root, fixture.binding)


def test_input_change_before_end_rehash_rejects(fixture, monkeypatch):
    original = c.Inputs.recheck
    def corrupt_then_recheck(self):
        fixture.samples_path.write_bytes(fixture.samples_path.read_bytes() + b' ')
        return original(self)
    monkeypatch.setattr(c.Inputs, 'recheck', corrupt_then_recheck)
    with pytest.raises(c.ContentError, match='INPUT_CHANGED_DURING_AUDIT'):
        c.check_command(fixture.root, fixture.binding)


def test_source_measurement_payload_never_copied_to_output(fixture):
    marker = 'SYNTHETIC_NONPUBLIC_SOURCE_MEASUREMENT'
    fixture.q['measurements'] = {'private_synthetic_values': marker}
    result = fixture.check()
    assert marker not in json.dumps(result) and 'measurements' not in result
