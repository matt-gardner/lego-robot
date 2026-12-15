"""Pure frozen-a037 consumer CONTENT checks; never native/provenance qualification.

Only ordinary JSON/JSONL files are read. No producer, adapter, physics, renderer,
model or native-validator imports. Caller-trusted pins bind every consumed byte.
Reports/errors contain projected pins, counts and fixed reason/ordinal locators;
never poses, measured joints, motor targets or raw source/sample dictionaries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

PLAN_SCHEMA = 'rust-lm-batch007-readonly-preparation-plan-v1'
PENDING = ['live training renderer binding', 'consumer dataset integration',
           'explicit admission and sensor/label qualification']
RENDER_INPUT = 'exact recorded portable state, live original-quality wrist renderer'
PHRASES = ('view', 'grasp', 'place', 'push')
LIMITATIONS = (
    'SHARED_CONTEXT_EXPOSURE_NONUSE_UNPROVABLE_ALL_FOUR_AFTER_CUTOFF',
    'SEED123_PLACE_JAW_DESTINATION_NOT_CLEAN_USEFUL',
    'PRE_INTENT_CANONICAL_BOX_FAILURE_AND_ABSENCE_EVIDENCE_RETAINED',
    'FAILED121_ZERO_TICK_REFUSAL_NO_RETRY', 'FAILED120_123_NATIVE_DESTINATION_GATES',
    'HASH_JSON_INTEGRITY_DOES_NOT_PROVE_VISUAL_SELECTION_OR_LM_INSPECTION',
    'MISSING_DISCLOSURE_NEVER_PROVES_NONEXPOSURE',
    'PRODUCER_HELD_ANCESTRY_NOT_INDEPENDENT_QUALIFICATION',
    'CONSUMER_CONTENT_AND_NATIVE_ACTION_CHECKS_PENDING',
)


class ContentError(ValueError):
    def __init__(self, code, *, row=None, sample=None, world_ordinal=None, command_ordinal=None):
        self.code = code
        self.locator = {k: v for k, v in (('row', row), ('sample', sample),
                        ('world_ordinal', world_ordinal), ('command_ordinal', command_ordinal)) if v is not None}
        super().__init__(code + (':' + json.dumps(self.locator, sort_keys=True) if self.locator else ''))


def need(ok, code, **locator):
    if not ok:
        raise ContentError(code, **locator)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pairs(items):
    result = {}
    for key, value in items:
        need(key not in result, 'DUPLICATE_JSON_KEY')
        result[key] = value
    return result


def nonfinite(_):
    raise ContentError('NONFINITE_JSON')


def decode(text):
    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=nonfinite)
    except json.JSONDecodeError:
        raise ContentError('MALFORMED_JSON') from None


def load(path):
    return decode(Path(path).read_text())


def records(path):
    with Path(path).open() as stream:
        for line in stream:
            need(bool(line.strip()), 'EMPTY_JSONL_RECORD')
            yield decode(line)


def safe(path, roots):
    path = Path(path)
    need(path.is_absolute() and '..' not in path.parts, 'UNSAFE_INPUT_PATH')
    for part in (path, *path.parents):
        need(not part.is_symlink(), 'SYMLINK_INPUT')
    path = path.resolve(strict=True)
    need(path.is_file() and any(path.is_relative_to(r) for r in roots), 'INPUT_SCOPE_ESCAPE')
    return path


def pin_shape(item):
    need(isinstance(item, dict) and set(item) == {'path', 'bytes', 'sha256'}, 'UNSUPPORTED_PIN_FIELDS')
    need(type(item['bytes']) is int and item['bytes'] >= 0 and isinstance(item['path'], str), 'MALFORMED_PIN')
    sha = item['sha256']
    need(isinstance(sha, str) and len(sha) == 64 and all(c in '0123456789abcdef' for c in sha), 'MALFORMED_DIGEST')


class Inputs:
    def __init__(self, roots):
        self.roots = tuple(Path(r).resolve(strict=True) for r in roots)
        self.checked = {}

    def bind(self, item, roots=None):
        pin_shape(item)
        path = safe(item['path'], roots or self.roots)
        identity = (item['bytes'], item['sha256'])
        need(path.stat().st_size == identity[0] and digest(path) == identity[1], 'CHANGED_INPUT_PIN')
        need(path not in self.checked or self.checked[path] == identity, 'COMPETING_INPUT_PINS')
        self.checked[path] = identity
        return path

    def projected(self, path):
        path = Path(path); size, sha = self.checked[path]
        return {'path': str(path), 'bytes': size, 'sha256': sha}

    def recheck(self):
        for path, (size, sha) in self.checked.items():
            safe(path, self.roots)
            need(path.stat().st_size == size and digest(path) == sha, 'INPUT_CHANGED_DURING_AUDIT')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def finite_tree(value):
    if isinstance(value, dict):
        for child in value.values(): finite_tree(child)
    elif isinstance(value, list):
        for child in value: finite_tree(child)
    elif type(value) is float:
        need(math.isfinite(value), 'NONFINITE_STATE_OR_METADATA')


def vector(value, code, **locator):
    need(isinstance(value, list) and len(value) == 6, code, **locator)
    need(all(type(v) in (int, float) and math.isfinite(v) for v in value), code, **locator)


def _check_command(inputs, root, binding):
    need(set(binding) == {'command', 'qualification', 'frames', 'scene', 'contract', 'samples'}, 'BINDING_FIELDS')
    root = Path(root).resolve(strict=True)
    cp = inputs.bind(binding['command'], (root,)); qp = inputs.bind(binding['qualification'], (root,))
    scene_path = inputs.bind(binding['scene'], (root,))
    need(cp.name == 'command.json' and qp == cp.parent / 'qualification.json', 'COMMAND_PATH_RELATION')
    command, q, scene = load(cp), load(qp), load(scene_path)
    need(q['command_sha256'] == inputs.projected(cp)['sha256']
         and command['source_scene_sha256'] == inputs.projected(scene_path)['sha256'], 'FROZEN_COMMAND_OR_SCENE_PIN')
    need(command['family_id'] == q['family_id'] == scene['family_id']
         and command['split'] == q['split'] == scene['frozen_family_split'], 'FROZEN_FAMILY_SPLIT')
    need(command['command']['scene_id'] == command['family_id']
         and q['phrase'] == command['command']['phrase'], 'FROZEN_COMMAND_IDENTITY')
    need(q['admitted'] is False and q['status'] in ('success', 'failed', 'unresolved'), 'ADMISSION_OR_OUTCOME')
    positive = q['status'] == 'success'
    frame_pins = binding['frames']; need(isinstance(frame_pins, list), 'SOURCE_PIN_LIST')
    paths = [inputs.bind(item, (root,)) for item in frame_pins]
    need(len(set(paths)) == len(paths), 'DUPLICATE_SOURCE_TAPE')
    sources = [{'path': p.relative_to(root).as_posix(), 'sha256': inputs.projected(p)['sha256']} for p in paths]
    need(q['source_frames'] == sources and q['executed_decisions'] == len(paths)
         and q['requested_decisions'] == q['executed_decisions'] + q['rejected_decisions'], 'ORDERED_SOURCE_DENOMINATOR')
    rows = []; prior = None
    for ordinal, path in enumerate(paths, command['first_event'] + 1):
        need(path == root / f'decision-{ordinal:03d}/frames.jsonl', 'SOURCE_DECISION_ORDER')
        tape_rows = 0
        for raw in records(path):
            index = len(rows); action, pre, post = raw['action'], raw['pre'], raw['post']
            need(raw['decision_id'] == ordinal, 'SOURCE_DECISION_ID', row=index)
            need(action['kind'] == 'joint_position_target' and action['units'] == 'radian', 'SOURCE_ACTION_UNITS', row=index)
            vector(action['joint_targets_rad'], 'SOURCE_ACTION_VECTOR', row=index)
            need(type(action['ticks']) is int and action['ticks'] > 0
                 and type(pre['tick']) is int and type(post['tick']) is int
                 and post['tick'] - pre['tick'] == action['ticks'], 'SOURCE_TICK_ALIGNMENT', row=index)
            finite_tree(pre); finite_tree(post)
            need(type(raw['dt_s']) in (int, float) and math.isfinite(raw['dt_s']) and raw['dt_s'] > 0
                 and math.isclose(post['time_s'] - pre['time_s'], action['ticks'] * raw['dt_s'], abs_tol=1e-9),
                 'SOURCE_TIME_ALIGNMENT', row=index)
            need(prior is None or canonical(prior) == canonical(pre), 'SOURCE_STATE_DISCONTINUITY', row=index)
            if not rows:
                need(pre['tick'] == command['start_tick'], 'STALE_COMMAND_START')
            # Retain only fields needed for content, not internal native diagnostics.
            rows.append({'pre': pre, 'post': post, 'action': action['joint_targets_rad']})
            prior = post; tape_rows += 1
        need(tape_rows > 0, 'EMPTY_SOURCE_TAPE')
    need(len(rows) == q['state_action_transitions'], 'SOURCE_ROW_COUNT')
    starts = list(range(4, len(rows) - 50 + 1)) if positive else []
    expected_consumer = {'history_steps': 4, 'action_targets': 50, 'complete_target_shape': [50, 6],
                         'starts': starts, 'structurally_compatible_starts': len(starts),
                         'training_ready_starts': 0, 'pending': PENDING}
    need(q['consumer'] == expected_consumer, 'CONSUMER_STARTS_OR_ELIGIBILITY')
    exports = sorted(cp.parent.glob('consumer-contract*/contract.json'))
    export_nodes = sorted(cp.parent.glob('consumer-contract*'))
    contract_path = samples_path = None
    if not positive:
        need(binding['contract'] is None and binding['samples'] is None and not exports
             and not export_nodes, 'NONPOSITIVE_EXPORT')
    else:
        need(binding['contract'] is not None and binding['samples'] is not None, 'MISSING_POSITIVE_EXPORT')
        contract_path = inputs.bind(binding['contract'], (cp.parent,))
        samples_path = inputs.bind(binding['samples'], (contract_path.parent,))
        need(exports == [contract_path] and export_nodes == [contract_path.parent], 'EXPORT_POPULATION')
        contract = load(contract_path)
        need(contract['schema'] == 'rust-lm-live-consumer-contract-v1', 'CONTRACT_SCHEMA')
        for key, expected in (('qualification', qp), ('command', cp), ('source_scene', scene_path)):
            ref = contract[key]
            need(set(ref) == {'path', 'sha256'} and safe(ref['path'], (root,)) == expected
                 and ref['sha256'] == inputs.projected(expected)['sha256'], 'CONTRACT_SOURCE_BINDING')
        ref = contract['samples']
        need(set(ref) == {'path', 'sha256'} and safe(contract_path.parent / ref['path'], (contract_path.parent,)) == samples_path
             and ref['sha256'] == inputs.projected(samples_path)['sha256'], 'SAMPLES_SOURCE_BINDING')
        need(contract['structural_full50_starts'] == len(starts) and contract['history_steps'] == 4
             and contract['action_targets'] == 50 and contract['training_ready_starts'] == 0
             and contract['admitted'] is False and contract['review_pngs_used'] is False
             and contract['weights_or_normalization_changed'] is False
             and contract['previous_commands'] == 'actual prior commands only', 'CONTRACT_FLAGS_OR_COUNTS')
        samples = records(samples_path); count = 0
        for sample_ordinal, index in enumerate(starts):
            sample = next(samples, None)
            need(isinstance(sample, dict), 'MISSING_SAMPLE', sample=sample_ordinal)
            need(set(sample) == {'history', 'action_targets_rad', 'target_source_rows', 'render_input',
                                'normalized', 'training_ready', 'command', 'family_id', 'split'},
                 'SAMPLE_FIELDS', sample=sample_ordinal)
            need(sample['command'] == command['command'] and sample['family_id'] == command['family_id']
                 and sample['split'] == command['split'], 'SAMPLE_FROZEN_COMMAND', sample=sample_ordinal)
            need(sample['render_input'] == RENDER_INPUT and sample['normalized'] is False
                 and sample['training_ready'] is False, 'SAMPLE_FLAGS', sample=sample_ordinal)
            need(isinstance(sample['history'], list) and len(sample['history']) == 4, 'HISTORY_SHAPE', sample=sample_ordinal)
            for context, row_index in zip(sample['history'], range(index-3, index+1), strict=True):
                need(set(context) == {'state', 'previous_command_rad', 'source_row', 'previous_command_source_row'},
                     'HISTORY_FIELDS', sample=sample_ordinal)
                need(type(context['source_row']) is int and type(context['previous_command_source_row']) is int
                     and context['source_row'] == row_index and context['previous_command_source_row'] == row_index-1,
                     'HISTORY_SOURCE_INDEX', sample=sample_ordinal)
                vector(context['previous_command_rad'], 'HISTORY_PREVIOUS_COMMAND_SHAPE', sample=sample_ordinal)
                finite_tree(context['state'])
                need(canonical(context['state']) == canonical(rows[row_index]['pre']), 'HISTORY_STATE', sample=sample_ordinal)
                need(context['previous_command_rad'] == rows[row_index-1]['action'], 'HISTORY_PREVIOUS_COMMAND_VALUE', sample=sample_ordinal)
            need(sample['target_source_rows'] == list(range(index, index+50))
                 and all(type(v) is int for v in sample['target_source_rows']), 'TARGET_SOURCE_INDICES', sample=sample_ordinal)
            targets = sample['action_targets_rad']
            need(isinstance(targets, list) and len(targets) == 50, 'TARGET_HORIZON', sample=sample_ordinal)
            for value in targets: vector(value, 'TARGET_VECTOR', sample=sample_ordinal)
            need(targets == [row['action'] for row in rows[index:index+50]], 'TARGET_SOURCE_VALUES', sample=sample_ordinal)
            count += 1
        need(next(samples, None) is None, 'EXTRA_SAMPLE')
    return {'producer_physical_status': q['status'], 'source_rows': len(rows), 'source_tapes': len(paths),
            'structural_starts': len(starts), 'verified_history_contexts': len(starts)*4,
            'verified_target_vectors': len(starts)*50, 'command': inputs.projected(cp),
            'qualification': inputs.projected(qp), 'scene': inputs.projected(scene_path),
            'ordered_source_frames': [inputs.projected(p) for p in paths],
            'contract': inputs.projected(contract_path) if contract_path else None,
            'samples': inputs.projected(samples_path) if samples_path else None,
            'qualified_useful_successes': 'UNASSESSED_NOT_COMPUTED', 'admitted': False, 'training_ready_starts': 0}


def check_command(root, binding, *, allowed_roots=()):
    """Check one caller-pinned command. No source values returned or exceptions echoed."""
    try:
        inputs = Inputs((root, *allowed_roots))
        report = _check_command(inputs, root, binding); inputs.recheck()
        return report
    except ContentError:
        raise
    except (KeyError, TypeError, IndexError, AttributeError, OSError, OverflowError, ValueError):
        raise ContentError('MALFORMED_OR_INACCESSIBLE_CONTENT') from None


def audit_preparation(plan_pin, *, allowed_roots):
    """Check exact007 all16 attempts from a caller-trusted preparation plan, no replay."""
    try:
        inputs = Inputs(allowed_roots); plan_path = inputs.bind(plan_pin); plan = load(plan_path)
        need(plan['schema'] == PLAN_SCHEMA and plan['qualified_useful_successes'] == 'UNASSESSED_NOT_COMPUTED'
             and plan['admitted'] is False and plan['training_ready_starts'] == 0
             and plan['native_replay_performed'] is False, 'PREPARATION_SCOPE')
        need(plan['limitations'] == list(LIMITATIONS), 'UNSUPPORTED_PREPARATION_LIMITATIONS')
        registry = {}
        for item in plan['integrity_pins']:
            pin_shape(item); path = Path(item['path'])
            need(path not in registry, 'DUPLICATE_REGISTRY_PIN'); registry[path] = item
        def ref(path):
            need(Path(path) in registry, 'UNPINNED_PREPARATION_REFERENCE')
            return registry[Path(path)]
        need(len(plan['worlds']) == 4 and [w['root'] for w in plan['worlds']] == [f'seed-{s}' for s in range(120,124)],
             'WORLD_POPULATION')
        reports = []; physical = contracts = rows = tapes = starts = events = refusals = 0
        for world_ordinal, world in enumerate(plan['worlds']):
            root = Path(world['original_journal_is_mutable_not_pinned']).parent
            need(root.name == world['root'] and len(world['ordered_commands']) == 4, 'COMMAND_POPULATION')
            all_events = world['ordered_events']; covered = []
            need([e['decision_id'] for e in all_events] == list(range(1, len(all_events)+1)), 'EVENT_POPULATION')
            for number, cp in enumerate(world['ordered_commands'], 1):
                need(cp['command'] == number and cp['phrase'] == PHRASES[number-1], 'COMMAND_ORDER')
                selected = [e for e in all_events if e['decision_id'] in cp['ordered_event_ids']]
                need([e['decision_id'] for e in selected] == cp['ordered_event_ids'], 'COMMAND_EVENT_ORDER')
                covered.extend(cp['ordered_event_ids']); frame_pins = []
                for event in selected:
                    events += 1
                    if event['kind'] == 'completed':
                        need(Path(event['frames']['path']) == root / f"decision-{event['decision_id']:03d}/frames.jsonl",
                             'PREPARATION_FRAME_EVENT_BINDING', world_ordinal=world_ordinal, command_ordinal=number)
                        frame_pins.append(event['frames'])
                    else:
                        need(event['kind'] == 'rejected_before_motion' and event['frames'] is None
                             and event['snapshot_after'] is None and event['start_tick'] == event['end_tick'], 'REFUSAL_SOURCE')
                        refusals += 1
                contract_pin = cp['consumer_contract']; samples_pin = None
                if contract_pin:
                    contract_path = inputs.bind(contract_pin, (root,)); contract = load(contract_path)
                    samples_pin = ref(contract_path.parent / contract['samples']['path'])
                need(cp['ordered_source_frames'] == [
                    {'path': Path(item['path']).relative_to(root).as_posix(), 'sha256': item['sha256']}
                    for item in frame_pins], 'PREPARATION_SOURCE_ORDER')
                binding = {'command': cp['command_pin'], 'qualification': cp['qualification_pin'],
                           'frames': frame_pins, 'scene': ref(root/'scene.json'),
                           'contract': contract_pin, 'samples': samples_pin}
                for item in [*frame_pins, binding['command'], binding['qualification'], binding['scene'], contract_pin, samples_pin]:
                    if item is not None:
                        pin_shape(item); need(item == ref(item['path']), 'PREPARATION_PIN_RELATION')
                try:
                    report = _check_command(inputs, root, binding)
                except ContentError as error:
                    raise ContentError(error.code, **error.locator, world_ordinal=world_ordinal,
                                       command_ordinal=number) from None
                need(report['producer_physical_status'] == cp['producer_physical_status']
                     and report['source_rows'] == cp['real_rows'] and report['structural_starts'] == cp['structural_starts'], 'PREPARATION_CONTENT_SUMMARY')
                report.update(world_ordinal=world_ordinal, command_ordinal=number)
                reports.append(report); rows += report['source_rows']; tapes += report['source_tapes']; starts += report['structural_starts']
                physical += int(report['producer_physical_status'] == 'success'); contracts += int(bool(contract_pin))
            need(covered == list(range(1, len(all_events)+1)), 'OMITTED_OR_DUPLICATED_ATTEMPT_EVENT')
        need(len(reports) == 16 and physical == contracts == 13 and events == 152 and refusals == 1
             and tapes == 151 and rows == 1339 and starts == 456, 'BATCH_CONTENT_DENOMINATOR')
        inputs.recheck()
        return {'schema': 'rust-lm-batch007-pure-consumer-content-audit-v1', 'content_integrity': 'PASS',
                'preparation_plan': inputs.projected(plan_path), 'commands': reports,
                'input_pins': [inputs.projected(p) for p in sorted(inputs.checked)],
                'counts': {'attempts': 16, 'physical_pass_contracts': contracts, 'physical_failures_retained': 3,
                           'source_rows': rows, 'ordered_source_tapes': tapes, 'structural_starts': starts,
                           'history_contexts': starts*4, 'target_vectors': starts*50},
                'inherited_preparation_limitations': list(LIMITATIONS),
                'native_geometry_and_teacher_provenance_qualification': 'NOT_PERFORMED',
                'qualified_useful_successes': 'UNASSESSED_NOT_COMPUTED', 'admitted': False, 'training_ready_starts': 0}
    except ContentError:
        raise
    except (KeyError, TypeError, IndexError, AttributeError, OSError, OverflowError, ValueError):
        raise ContentError('MALFORMED_OR_INACCESSIBLE_CONTENT') from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--allow-input-root', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); output = args.output.absolute()
    need(not any(output.resolve().is_relative_to(p.resolve()) for p in args.allow_input_root), 'OUTPUT_OVERLAPS_INPUTS')
    report = audit_preparation({'path': str(args.plan), 'bytes': args.plan.stat().st_size,
                               'sha256': args.plan_sha256}, allowed_roots=args.allow_input_root)
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    output.chmod(0o644)
    print(json.dumps({'report_sha256': digest(output), 'counts': report['counts'],
                      'qualified_useful_successes': 'UNASSESSED_NOT_COMPUTED', 'admitted': False, 'training_ready_starts': 0}))


if __name__ == '__main__':
    main()
