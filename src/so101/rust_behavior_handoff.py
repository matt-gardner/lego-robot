"""Pure, read-only preparation of the EXACT stopped batch007 complete handoff.

This is NOT native replay/qualification, visual validation, proof of LM inspection
or private-pose nonuse. Only caller-trusted input hashes authenticate the packet.
No physics, renderer, producer, or historical-validator modules are imported.
Other schemas, continuation/suffix handling and native validation are unsupported.
CLI output must be outside input scopes; no output is written unless all checks
(including an end-of-read rehash) pass. Reports never contain poses/motor targets.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

SCHEMA = 'rust-lm-postcompletion-all-four-handoff-v2-provenance-separated'
FREEZE_SHA = '85f6c4529d1efa7b6e7a3f30d7d56a40f547cb2059704b7f91b54913cd5760ec'
HANDOFF_SHA = '1b68db0d182a13ed734f17d44c4644a6fba62076545f55db8b86fdbce3807497'
SOURCE = 'a03742c41d66f5de1690b489ce0057369d39e41c'
NATIVE = 'a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177'
PHRASES = ('view', 'grasp', 'place', 'push')
# Event denominators include the rejected121 decision; rows are real producer rows.
POPULATION = {
    120: ('3001', (6, 17, 7, 9), (58, 144, 62, 84)),
    121: ('3005', (7, 17, 7, 3), (64, 144, 62, 16)),
    122: ('3004', (7, 17, 7, 9), (66, 144, 62, 82)),
    123: ('3003', (6, 17, 6, 10), (60, 144, 52, 95)),
}
CUTOFFS = {120: 18, 121: 19, 122: 19, 123: 18}
CONTROL_NAMES = {'rust_behavior_collection.py', 'rust_camera_teacher.py',
                 'rust_camera_pixel_support.py', 'rust_release_observer.py'}
HISTORICAL_FILES = frozenset(
    '/workspace/lego-data-scale/src/so101/' + name for name in CONTROL_NAMES
) | {'/workspace/lego-data-scale/.venv/lib/python3.12/site-packages/legophys/'
     '_native.cpython-312-aarch64-linux-gnu.so'}
EXPOSURE_TOOL = 'command-5f2fa447-cbc6-420e-93d5-bcf16fffabbf'
SETUP_JOB = 'command-e4f18bcb-9b8a-4abb-b95e-f94f8b0b5eef'
ABSENCE_JOB = 'command-067eb4e4-aa15-4f10-9e25-d497fc9f7969'
REFUSAL_JOB = 'command-ffa3c20a-4127-4000-bdce-3404116c0c3e'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'duplicate JSON key')
        result[key] = value
    return result


def _constant(_):
    raise ValueError('nonfinite JSON value')


def load(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=_pairs, parse_constant=_constant)


def lines(path):
    with Path(path).open() as stream:
        for line in stream:
            require(bool(line.strip()), 'blank JSONL record')
            yield json.loads(line, object_pairs_hook=_pairs, parse_constant=_constant)


def safe_path(path, scopes):
    """Reject traversal and symlinks, including symlinks pointing back in scope."""
    path = Path(path)
    require(path.is_absolute() and '..' not in path.parts, 'nonabsolute/traversing input path')
    for component in (path, *path.parents):
        require(not component.is_symlink(), 'symlink input unsupported')
    resolved = path.resolve(strict=True)
    require(any(resolved.is_relative_to(scope) for scope in scopes), 'input path escapes allowed scope')
    require(resolved.is_file(), 'input is not an ordinary file')
    return resolved


def _pin_fields(item):
    require(isinstance(item, dict) and set(item) == {'path', 'bytes', 'sha256'},
            'unsupported full-pin fields')
    require(type(item['bytes']) is int and item['bytes'] >= 0, 'malformed pin length')
    require(isinstance(item['sha256'], str) and re.fullmatch('[0-9a-f]{64}', item['sha256']),
            'malformed digest')


def _logical_path(path):
    """Validate an explicit logical spelling without requiring a peer file to exist."""
    path = Path(path)
    require(path.is_absolute() and '..' not in path.parts, 'nonabsolute/traversing logical path')
    for component in (path, *path.parents):
        require(not component.is_symlink(), 'symlink logical path unsupported')
    return path


class Pins:
    def __init__(self, scopes, *, file_providers=(), provider_roots=(), historical_pins=()):
        self.scopes = tuple(Path(p).resolve(strict=True) for p in scopes)
        self.checked, self.providers, self.provider_expected = {}, {}, {}
        roots = tuple(_logical_path(p).resolve(strict=True) for p in provider_roots)
        require(all(p.is_dir() for p in roots), 'provider root is not a directory')
        self.provider_roots = roots
        historical = {}
        for item in historical_pins:
            _pin_fields(item)
            logical = _logical_path(item['path'])
            require(logical not in historical, 'duplicate historical header pin')
            historical[logical] = item
        pairs = file_providers.items() if isinstance(file_providers, dict) else file_providers
        for pair in pairs:
            require(isinstance(pair, (tuple, list)) and len(pair) == 2, 'malformed file-provider pair')
            logical, actual = _logical_path(pair[0]), pair[1]
            require(str(logical) in HISTORICAL_FILES and logical in historical,
                    'file provider is not an allowed existing historical header pin')
            require(logical not in self.providers, 'duplicate logical file provider')
            require(bool(roots), 'file providers require explicit provider roots')
            actual = safe_path(actual, roots)
            require(str(actual) not in HISTORICAL_FILES and actual != logical,
                    'provider chains/self-mapping unsupported')
            expected = historical[logical]
            require(actual.stat().st_size == expected['bytes'] and digest(actual) == expected['sha256'],
                    'historical provider size/hash mismatch')
            self.providers[logical] = actual
            self.provider_expected[logical] = (expected['bytes'], expected['sha256'])

    def _location(self, path, scopes=None):
        logical = _logical_path(path)
        if logical in self.providers:
            require(scopes is None or any(logical.is_relative_to(p) for p in scopes),
                    'provider cannot satisfy a world/data-scoped reference')
            return logical, safe_path(self.providers[logical], self.provider_roots)
        actual = safe_path(logical, scopes or self.scopes)
        return actual, actual

    def pin(self, item, scopes=None):
        _pin_fields(item)
        path, actual = self._location(item['path'], scopes)
        value = (item['bytes'], item['sha256'])
        require(path not in self.provider_expected or value == self.provider_expected[path],
                'provider conflicts with historical header identity')
        require(actual.stat().st_size == value[0] and digest(actual) == value[1], 'changed input pin')
        require(path not in self.checked or self.checked[path] == value, 'competing pins')
        self.checked[path] = value
        return path

    def walk(self, value):
        if isinstance(value, dict):
            if {'path', 'bytes', 'sha256'} <= value.keys():
                self.pin(value)
            for child in value.values():
                self.walk(child)
        elif isinstance(value, list):
            for child in value:
                self.walk(child)

    def ref(self, path, sha=None, members=None):
        path, _ = self._location(path)
        require(path in self.checked and (members is None or path in members), 'unpinned/foreign reference')
        require(sha is None or sha == self.checked[path][1], 'reference hash mismatch')
        size, actual_sha = self.checked[path]
        # Construct, never return/copy an untrusted input dictionary.
        return {'path': str(path), 'bytes': size, 'sha256': actual_sha}

    def sha_ref(self, path, sha):
        """Hash-only geometry link: historical providers cannot resolve data links."""
        require(_logical_path(path) not in self.providers, 'provider cannot satisfy a geometry source link')
        path = safe_path(path, self.scopes)
        return self.ref(self.pin({'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha}))

    def recheck(self):
        require(set(self.providers) <= self.checked.keys(), 'unused/unlisted historical provider')
        for path, (size, sha) in self.checked.items():
            _, actual = self._location(path)
            require(actual.stat().st_size == size and digest(actual) == sha, 'input changed during preparation')

    def provider_provenance(self):
        return [{'logical_pin': self.ref(logical),
                 'verified_counterpart': {'path': str(actual), 'bytes': self.checked[logical][0],
                                          'sha256': self.checked[logical][1]},
                 'historical_producer_commit': SOURCE, 'method': 'ORDINARY_FILE_SIZE_SHA256_ONLY_NO_LOAD'}
                for logical, actual in sorted(self.providers.items())]


def _no_promotion(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key == 'admitted':
                require(child is False, 'false admission claim')
            if key in ('training_ready_starts', 'training_ready'):
                require(type(child) is int and child == 0, 'false training readiness')
            _no_promotion(child)
    elif isinstance(value, list):
        for child in value:
            _no_promotion(child)


def _support(pins, path, root, members, command_path, frame, tick, controls):
    support = load(path)
    require(support['schema'] == 'lm-selected-rgbd-action-support-v3', 'unsupported RGB-D support')
    require(support['source_frame'] == frame and support['native_tick'] == tick, 'stale support')
    require(support['motor_action_chosen'] is False and support['dynamics_advanced'] is False, 'support action/dynamics claim')
    require(support['source_sha256'] == controls['rust_camera_pixel_support.py'], 'support source mismatch')
    meta_path = root / (frame + '.json')
    metadata_ref = pins.ref(meta_path, support['source_metadata_sha256'], members)
    meta = load(meta_path)
    require(meta['frame_id'] == frame and meta['tick'] == tick, 'support observation mismatch')
    wrist = pins.ref(root / meta['wrist'], support['source_wrist_sha256'], members)
    require(meta['wrist_sha256'] == wrist['sha256'], 'support wrist mismatch')
    depth = pins.ref(root / meta['depth'], support['depth_sha256'], members)
    index, center = support['selected_visible_object_pixel_xy'], support['sample_center_uv_px']
    require(len(index) == len(center) == 2 and all(type(v) is int for v in index), 'support pixel index malformed')
    require(all(center[i] == index[i] + .5 and 0 <= index[i] < meta['camera'][key]
                for i, key in enumerate(('width', 'height'))), 'support pixel-center mismatch')
    ref = support['frozen_destination_command']
    require(safe_path(ref['path'], (root,)) == command_path, 'support belongs to another command')
    command_ref = pins.ref(command_path, ref['sha256'], members)
    return {'support': pins.ref(path, members=members), 'metadata': metadata_ref,
            'wrist': wrist, 'depth': depth, 'frozen_command': command_ref,
            'source_sha256': support['source_sha256']}


def _contract(pins, folder, root, members, command_path, q, starts):
    export = folder / 'consumer-contract-v1'
    if q['status'] != 'success':
        require({p.name for p in folder.iterdir()} == {'command.json', 'qualification.json'}
                and not export.exists() and not any(p.is_relative_to(export) for p in members),
                'failed command has positive export or unsupported extra member')
        return None
    require({p.name for p in folder.iterdir()} == {'command.json', 'qualification.json', 'consumer-contract-v1'},
            'successful command has unsupported extra member')
    receipt_path = export / 'contract.json'
    pins.ref(receipt_path, members=members)
    receipt = load(receipt_path)
    _no_promotion(receipt)
    require(receipt['schema'] == 'rust-lm-live-consumer-contract-v1', 'unsupported consumer contract')
    for key, expected in (('qualification', folder / 'qualification.json'), ('command', command_path), ('source_scene', root / 'scene.json')):
        ref = receipt[key]
        require(safe_path(ref['path'], (root,)) == expected, 'consumer source link changed')
        pins.ref(expected, ref['sha256'], members)
    require(receipt['history_steps'] == 4 and receipt['action_targets'] == 50
            and receipt['structural_full50_starts'] == len(starts)
            and receipt['review_pngs_used'] is False and receipt['weights_or_normalization_changed'] is False
            and receipt['previous_commands'] == 'actual prior commands only', 'consumer contract changed')
    sample_ref = receipt['samples']
    samples = safe_path(export / sample_ref['path'], (export,))
    pins.ref(samples, sample_ref['sha256'], members)
    require(sum(1 for _ in lines(samples)) == len(starts), 'consumer sample count mismatch')
    # Shapes/history contents require later dedicated validation; no targets emitted.
    return pins.ref(receipt_path, members=members)


def _provenance(pins, packet, base, world_plans):
    provenance = packet['teacher_provenance']
    require(provenance['exposure_tool_id'] == EXPOSURE_TOOL, 'missing/changed exposure provenance')
    require(provenance['per_world_first_subsequent_decision'] ==
            {f'seed-{seed}': cutoff + 1 for seed, cutoff in CUTOFFS.items()}, 'exposure cutoff population changed')
    require(provenance['independent_qualified_success_increment_claimed'] == 0, 'independent positive claim')
    expected = {'batch007-shared-context-exposure-001.json', 'batch007-place-setup-disclosure-001.json',
                'seed-120/pose-exposure-disclosure-002.json', 'seed-123/place-destination-selection-limitation-001.json'}
    records = provenance['exposure_disclosures']
    require(len(records) == len(expected), 'disclosure population changed')
    seen, result = set(), []
    for entry in records:
        original = pins.pin(entry['original'], (base,))
        relative = original.relative_to(base).as_posix()
        require(relative in expected and relative not in seen, 'missing/duplicate disclosure')
        seen.add(relative)
        copy = pins.pin(entry['immutable_copy'], (base,))
        require(original != copy and original.read_bytes() == copy.read_bytes(), 'disclosure copy changed')
        result.append({'reason_code': relative, 'original': pins.ref(original), 'immutable_copy': pins.ref(copy)})
    shared = load(base / 'batch007-shared-context-exposure-001.json')
    require(shared['nonuse_software_provable'] is False and shared['exposure_tool_id'] == EXPOSURE_TOOL,
            'shared exposure limitation changed')
    boundaries = shared['at_exposure_completed_boundaries']
    require(len(boundaries) == 4 and len({x['root'] for x in boundaries}) == 4, 'exposure boundary population changed')
    for world in world_plans:
        seed = int(world['root'].split('-')[1]); cutoff = CUTOFFS[seed]
        candidates = [x for x in boundaries if x['root'] == world['root']]
        require(len(candidates) == 1, 'missing exposure boundary')
        boundary = candidates[0]
        event = world['ordered_events'][cutoff - 1]
        require(boundary['decision'] == cutoff and boundary['first_subsequent_decision'] == cutoff + 1
                and boundary['observation'] == f'observation-{cutoff:03d}' and boundary['tick'] == event['end_tick'],
                'exposure safe boundary changed')
    original = load(base / 'seed-120/pose-exposure-disclosure-002.json')
    require(original['nonuse_software_provable'] is False and original['tool_command_id'] == EXPOSURE_TOOL
            and original['boundary'] == 'observation-018', 'original exposure disclosure changed')
    limitation = load(base / 'seed-123/place-destination-selection-limitation-001.json')
    require(limitation['command'] == 'command-003' and limitation['frame'] == 'observation-023'
            and limitation['destination_replaced'] is False, 'invalid destination limitation changed')
    setup = load(base / 'batch007-place-setup-disclosure-001.json')
    require(setup['failed_tool_id'] == SETUP_JOB and setup['reconciliation_tool_id'] == ABSENCE_JOB
            and setup['dynamics_advanced'] is False and setup['existing_trajectory_modified'] is False
            and len(setup['invalid_lm_object_boxes']) == 4, 'pre-intent setup failure evidence missing')
    jobs = packet['exact_terminal_receipts']; by_job = {}
    for job in jobs:
        terminal = job['actual_tool_terminal_return']; name = terminal['job_id']
        require(name not in by_job, 'duplicate terminal receipt')
        by_job[name] = job
    for name, code in ((SETUP_JOB, 1), (ABSENCE_JOB, 0), (REFUSAL_JOB, 1)):
        require(name in by_job and by_job[name]['actual_tool_terminal_return']['exit_code'] == code,
                'missing failure/absence terminal receipt')
        pins.pin(by_job[name]['exact_copied_stdout'])
    return result


def _prepare(inventory, freeze_path, allowed_roots, expected_inventory_sha256, expected_freeze_sha256,
             file_providers, provider_roots):
    inventory, freeze_path = Path(inventory), Path(freeze_path)
    base = freeze_path.parent.resolve(strict=True)
    inventory = safe_path(inventory, (base,))
    require(digest(inventory) == expected_inventory_sha256, 'handoff digest differs from trusted caller pin')
    packet = load(inventory)
    require(packet['schema'] == SCHEMA, 'unsupported handoff schema')
    _no_promotion(packet)
    pins = Pins((base, *allowed_roots), file_providers=file_providers, provider_roots=provider_roots,
                historical_pins=[packet['native'], *packet['control_sources']])
    pins.walk(packet)
    freeze_path = safe_path(freeze_path, (base,))
    ref = packet['original_prospective_freeze']
    require(pins.pin(ref, (base,)) == freeze_path and ref['sha256'] == expected_freeze_sha256,
            'handoff not bound to trusted original prospective freeze')
    freeze = load(freeze_path)
    require(freeze['schema'] == 'rust-lm-independent-batch-population-v1'
            and freeze['population_fixed_before_any_world_or_outcome'] is True
            and freeze['producer_commit'] == packet['source_head'] == SOURCE
            and freeze['native_sha256'] == packet['native']['sha256'] == NATIVE
            and freeze['admitted'] is False, 'original population identity changed')
    specs = freeze['families']
    require(len(specs) == 4 and {x['seed'] for x in specs} == set(POPULATION), 'frozen world population changed')
    require(len({x['root'] for x in specs}) == 4, 'duplicate frozen root')
    entries = packet['worlds']
    require(len(entries) == 4 and {w['root'] for w in entries} == {f'seed-{s}' for s in POPULATION},
            'handoff world population changed')
    controls = packet['control_sources']
    require(len(controls) == 4 and {Path(x['path']).name for x in controls} == CONTROL_NAMES, 'source-control population changed')
    controls = {Path(x['path']).name: x['sha256'] for x in controls}
    plans, physical = [], Counter()
    all_rows = all_starts = event_total = completed_total = 0
    for spec in sorted(specs, key=lambda x: x['seed']):
        seed = spec['seed']; name = f'seed-{seed}'
        require(spec['root'] == name and spec['part_id'] == POPULATION[seed][0], 'world root/part changed')
        root = base / name
        require(root.is_dir() and not root.is_symlink(), 'world root missing/symlink')
        entry = next(w for w in entries if w['root'] == name)
        members = [pins.pin(x, (root,)) for x in entry['inventory']]
        require(len(set(members)) == len(members), 'duplicate world inventory member')
        members = set(members)
        actual = set()
        for path in root.rglob('*'):
            require(not path.is_symlink(), 'symlink world member')
            if path.is_file():
                actual.add(path)
        original = root / 'teacher-events.jsonl'
        require(original not in members and actual == members | {original}, 'world inventory membership mismatch')
        copied = pins.pin(entry['immutable_copied_event_prefix'], (inventory.parent,))
        require(copied != original and original.read_bytes() == copied.read_bytes(), 'journal differs from exact stopped prefix; suffix unsupported')
        events = list(lines(copied)); limits, row_counts = POPULATION[seed][1:]
        require(len(events) == entry['cutoff_event_count'] == sum(limits)
                and [e['decision_id'] for e in events] == list(range(1, len(events) + 1)), 'event population/order changed')
        require({p.name for p in root.glob('decision-*')} == {f'decision-{i:03d}' for i in range(1, len(events) + 1)}, 'decision directory population changed')
        require({p.name for p in root.glob('command-*')} == {f'command-{i:03d}' for i in range(1, 5)}, 'command directory population changed')
        scene_path = root / 'scene.json'; pins.ref(scene_path, members=members); scene = load(scene_path); _no_promotion(scene)
        require(not scene.get('continuation_parent') and scene['source_commit'] == SOURCE
                and scene['seed'] == seed and scene['physics']['native_sha256'] == NATIVE, 'unsupported world identity/continuation')
        family_path = root / 'family-freeze.json'; pins.ref(family_path, scene['family_freeze_sha256'], members); family = load(family_path)
        offset = spec['independent_standby_offset_m']
        require(scene['standby_offset_m'] == family['standby_offset_m'] == offset
                and len(offset) == 3 and all(type(v) in (int, float) for v in offset),
                'original frozen family offset changed')
        identity = hashlib.sha256(json.dumps({
            'schema': 'rust-lm-behavior-trajectories-v2', 'seed': seed,
            'template': scene['source_robot_template_sha256'], 'part': family['part_sha256'],
            'standby_offset_m': [float(v) for v in offset]},
            sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        require(identity == family['family_id'] and family['part_sha256'] == scene['source_part_manifest_sha256']
                and int(hashlib.sha256(('rust-v1:' + identity).encode()).hexdigest(), 16) / 2**256 >= .2,
                'prospective family hash/split rule changed')
        require(family['family_id'] == scene['family_id'] == entry['family_id']
                and family['split'] == scene['frozen_family_split'] == entry['split'] == 'train'
                and family['part_id'] == spec['part_id'] and family['frozen_before_world_initialization'] is True,
                'family/split changed')
        require(scene['producer_sha256'] == controls['rust_behavior_collection.py']
                and scene['wrapper_sha256'] == controls['rust_camera_teacher.py'], 'world source links changed')
        scene_sources = [pins.sha_ref(scene[key], scene[sha_key]) for key, sha_key in (
            ('scene_xml_path', 'scene_xml_sha256'), ('source_part_manifest', 'source_part_manifest_sha256'),
            ('source_robot_template', 'source_robot_template_sha256'))]
        initial = scene['initial_snapshot']; last_safe = pins.ref(root / initial['path'], initial['sha256'], members)
        tick = scene['initial_state']['tick']; frame = 'observation-000'
        commands = entry['commands']
        require(len(commands) == 4 and [q['command'] for q in commands] == [1, 2, 3, 4], 'command population/order changed')
        cursor = 0; event_plans = []; command_plans = []; support_plans = {}; previous_q = None
        for number, (phrase, requested, expected_rows) in enumerate(zip(PHRASES, limits, row_counts, strict=True), 1):
            folder = root / f'command-{number:03d}'; cp = folder / 'command.json'; qp = folder / 'qualification.json'
            cref = pins.ref(cp, members=members); qref = pins.ref(qp, members=members)
            command, q = load(cp), load(qp); _no_promotion(command); _no_promotion(q)
            summary = commands[number - 1]
            status = 'failed' if phrase == 'push' and seed != 122 else 'success'
            require(command['command']['phrase'] == q['phrase'] == summary['phrase'] == phrase
                    and q['status'] == summary['producer_physical_status'] == status, 'command outcome/phrase changed')
            require(pins.pin(summary['qualification'], (root,)) == qp
                    and command['source_scene_sha256'] == pins.ref(scene_path)['sha256']
                    and q['command_sha256'] == cref['sha256'] and q['qualifier_source_sha256'] == controls['rust_behavior_collection.py'], 'command/qualifier source mismatch')
            require(command['family_id'] == q['family_id'] == entry['family_id']
                    and command['split'] == q['split'] == 'train', 'command family/split changed')
            require(command['first_event'] == cursor and command['start_tick'] == tick and command['start_frame'] == frame,
                    'command safe-boundary/grouping mismatch')
            require(q['attempt_denominator'] == 1 and q['generic_full_task_force_grade'] is False
                    and q['calibrated_force_grade'] == 'unresolved', 'attempt/force claim changed')
            rejected = int(seed == 121 and number == 4)
            for key, value in (('requested_decisions', requested), ('executed_decisions', requested - rejected),
                               ('rejected_decisions', rejected), ('state_action_transitions', expected_rows)):
                require(q[key] == value, 'command denominator changed')
            require(summary['requested_decisions'] == requested and summary['executed_decisions'] == requested - rejected
                    and summary['rejected_decisions'] == rejected and summary['real_transitions'] == expected_rows
                    and summary['checks'] == q['checks'], 'handoff command summary changed')
            consumer = q['consumer']; starts = list(range(4, expected_rows - 49)) if status == 'success' else []
            require(consumer['history_steps'] == 4 and consumer['action_targets'] == 50
                    and consumer['complete_target_shape'] == [50, 6] and consumer['starts'] == starts
                    and consumer['structurally_compatible_starts'] == summary['structural_starts'] == len(starts), 'consumer history/full50 population changed')
            selected = events[cursor:cursor + requested]; sources = []; count = 0; current_ids = []
            ancestry = None
            if phrase == 'place':
                hold = command['initial_hold_evidence']; prior_path = root / 'command-002/qualification.json'
                require(previous_q is not None and previous_q['status'] == 'success'
                        and safe_path(hold['path'], (root,)) == prior_path, 'PLACE producer held-evidence ancestry changed')
                ancestry = pins.ref(prior_path, hold['sha256'], members)
            for event in selected:
                decision_id = event['decision_id']; current_ids.append(decision_id)
                df = root / f'decision-{decision_id:03d}'; dp = df / 'decision.json'; rp = df / 'result.json'
                dref, rref = pins.ref(dp, members=members), pins.ref(rp, members=members)
                require(load(rp) == event, 'result differs from journal')
                decision = load(dp)
                require(decision['decision_id'] == decision_id and decision['input_state_tick'] == tick
                        and decision['observed_frame_id'] == event['observed_frame_id'] == frame
                        and decision['source_sha256'] == controls['rust_camera_teacher.py'], 'decision boundary/source mismatch')
                mp = root / (frame + '.json'); mref = pins.ref(mp, members=members); meta = load(mp)
                require(meta['frame_id'] == frame and meta['tick'] == tick, 'decision observation stale')
                pins.ref(root / meta['wrist'], decision['observed_wrist_sha256'], members)
                require(meta['wrist_sha256'] == decision['observed_wrist_sha256'], 'wrist metadata mismatch')
                auxiliary_refs = []
                for aux in decision.get('observed_aux_frames', []):
                    aux_path = root / (aux['frame_id'] + '.json')
                    auxiliary_refs.append(pins.ref(aux_path, aux['metadata_sha256'], members))
                    aux_meta = load(aux_path)
                    require(aux_meta['native_tick'] == tick and aux_meta['frame_id'] == aux['frame_id'],
                            'decision auxiliary observation stale')
                    pins.ref(root / aux_meta['image'], aux['image_sha256'], members)
                    require(aux_meta['sha256'] == aux['image_sha256'], 'auxiliary image metadata mismatch')
                ep = {'decision_id': decision_id, 'kind': event['status'], 'start_tick': tick,
                      'decision': dref, 'result': rref, 'observed_metadata': mref,
                      'auxiliary_metadata': auxiliary_refs,
                      'safe_snapshot_before': last_safe, 'frames': None, 'snapshot_after': None,
                      'support_binding': None, 'bounded_source_plan': None}
                support = decision.get('selected_rgbd_support'); arg_support = decision['arguments'].get('selected_rgbd_support')
                require(bool(support) == bool(arg_support), 'support decision/argument link mismatch')
                if support:
                    require(support['schema'] == 'lm-selected-rgbd-action-support-v3', 'decision support schema changed')
                    sp = safe_path(root / support['path'], (root,))
                    require(sp == safe_path(root / arg_support, (root,)), 'support argument pointer mismatch')
                    pins.ref(sp, support['sha256'], members)
                    ep['support_binding'] = _support(pins, sp, root, members, cp, frame, tick, controls)
                    support_plans[str(sp)] = ep['support_binding']
                if decision['arguments'].get('record_release_geometry'):
                    require(decision['release_observer_source_sha256'] == controls['rust_release_observer.py'], 'release source changed')
                if event['status'] == 'completed':
                    tape = safe_path(root / event['frames'], (df,)); tref = pins.ref(tape, members=members)
                    sources.append({'path': event['frames'], 'sha256': tref['sha256']})
                    rows = 0
                    for row in lines(tape):
                        require(row['decision_id'] == decision_id and row['pre']['tick'] == tick, 'tape decision/tick chain changed')
                        ticks = row['action']['ticks']
                        require(type(ticks) is int and ticks > 0 and row['post']['tick'] == tick + ticks, 'tape tick increment invalid')
                        require(len(row['action']['joint_targets_rad']) == 6, 'motor target shape invalid')
                        tick += ticks; rows += 1
                    require(rows > 0 and event['tick'] == tick and event['next_frame_id'] == f'observation-{decision_id:03d}', 'completed event boundary mismatch')
                    snapshot_path = safe_path(root / event['snapshot'], (df,))
                    require(snapshot_path.name == 'after.snapshot04', 'completed snapshot source link changed')
                    last_safe = pins.ref(snapshot_path, event['snapshot_sha256'], members)
                    frame = event['next_frame_id']; after_meta = load(root / (frame + '.json'))
                    pins.ref(root / (frame + '.json'), members=members)
                    require(after_meta['frame_id'] == frame and after_meta['tick'] == tick, 'terminal metadata changed')
                    pins.ref(root / after_meta['wrist'], after_meta['wrist_sha256'], members)
                    pins.ref(root / after_meta['overview'], after_meta['overview_sha256'], members)
                    aux = event['side_observation']; pins.ref(root / aux['image'], aux['sha256'], members)
                    require(aux['native_tick'] == tick, 'side observation stale')
                    ep.update(frames=tref, snapshot_after=last_safe, bounded_source_plan=pins.ref(df / 'bounded-plan.json', members=members))
                    count += rows; completed_total += 1
                else:
                    require(seed == 121 and decision_id == 34 and event['status'] == 'rejected_before_motion'
                            and event['native_ticks_executed'] == 0 and event['tick'] == tick
                            and event['error'] == 'bounded teacher-selected contact offset limited to15mm'
                            and not any(k in event for k in ('frames', 'snapshot', 'next_frame_id')),
                            'unsupported rejected/unsafe/open event')
                    require({p.name for p in df.iterdir()} == {'decision.json', 'result.json'}, 'refusal has invented tape/snapshot')
                    ep['limitation_code'] = 'ZERO_TICK_REFUSAL_NO_REPLAY_ACTION'
                ep['end_tick'] = tick; event_plans.append(ep)
            require(count == expected_rows and q['source_frames'] == sources, 'ordered source tape population changed')
            terminal = q['terminal_image']; require(terminal['frame_id'] == frame, 'qualification terminal frame mismatch')
            pins.ref(root / load(root / (frame + '.json'))['wrist'], terminal['sha256'], members)
            export = _contract(pins, folder, root, members, cp, q, starts)
            command_plans.append({'command': number, 'phrase': phrase, 'producer_physical_status': status,
                                  'requested_decisions': requested, 'executed_decisions': requested - rejected,
                                  'rejected_decisions': rejected, 'real_rows': count, 'structural_starts': len(starts),
                                  'command_pin': cref, 'qualification_pin': qref, 'ordered_event_ids': current_ids,
                                  'ordered_source_frames': sources, 'producer_hold_ancestry_only': ancestry,
                                  'consumer_contract': export, 'qualified_useful_successes': 'UNASSESSED_NOT_COMPUTED'})
            if status == 'success':
                physical[phrase] += 1; all_rows += count; all_starts += len(starts)
            cursor += requested; previous_q = q
        # Preserve every V3 support, including unused measurements, without choosing actions.
        for path in sorted(members):
            if path.suffix == '.json':
                obj = load(path)
                if isinstance(obj, dict) and obj.get('schema') == 'lm-selected-rgbd-action-support-v3':
                    ref = obj['frozen_destination_command']; cp = safe_path(ref['path'], (root,))
                    require(cp in {root / f'command-{i:03d}/command.json' for i in range(1, 5)}, 'support source is not command')
                    binding = _support(pins, path, root, members, cp, obj['source_frame'], obj['native_tick'], controls)
                    matching = next(c for c in command_plans if c['command_pin']['path'] == str(cp))
                    ids = matching['ordered_event_ids']; begin, end = event_plans[ids[0]-1]['start_tick'], event_plans[ids[-1]-1]['end_tick']
                    require(begin <= obj['native_tick'] <= end, 'support outside command boundary')
                    support_plans[str(path)] = binding
        plans.append({'root': name, 'family_id': entry['family_id'], 'split': 'train',
                      'original_journal_is_mutable_not_pinned': str(original),
                      'immutable_event_prefix': pins.ref(copied),
                      'prefix_mode': 'EXACT_STOPPED_FULL_EQUALITY_NO_SUFFIX',
                      'ordered_commands': command_plans, 'ordered_events': event_plans,
                      'all_v3_support_bindings': list(support_plans.values()),
                      'ordered_scene_source_pins': scene_sources,
                      'terminal_safe_snapshot': last_safe, 'terminal_tick': tick})
        event_total += len(events)
    require(event_total == 152 and completed_total == 151 and sum(physical.values()) == 13
            and all_rows == 1144 and all_starts == 456, 'aggregate population changed')
    require(packet['batch007_physical_totals'] == {
        'command_attempts': 16, 'producer_physical_successes': 13, 'failed': 3, 'unresolved': 0,
        'physical_success_transitions': 1144, 'structural_starts': 456, 'training_ready_starts': 0,
        'physical_successes_by_command': dict(physical)}, 'aggregate handoff summary changed')
    disclosures = _provenance(pins, packet, base, plans)
    pins.recheck()
    # The unpinned mutable journals also need an end-of-read comparison.
    for world in plans:
        require(Path(world['original_journal_is_mutable_not_pinned']).read_bytes() ==
                Path(world['immutable_event_prefix']['path']).read_bytes(), 'journal changed during preparation')
    require(digest(inventory) == expected_inventory_sha256, 'handoff changed during preparation')
    return {'schema': 'rust-lm-batch007-readonly-preparation-plan-v1', 'integrity': 'PASS',
            'native_replay_performed': False, 'native_qualification': 'NOT_PERFORMED',
            'qualified_useful_successes': 'UNASSESSED_NOT_COMPUTED', 'admitted': False,
            'training_ready_starts': 0, 'source_head': SOURCE,
            'input_handoff': {'path': str(inventory), 'sha256': expected_inventory_sha256},
            'original_freeze': pins.ref(freeze_path),
            'file_provider_provenance': pins.provider_provenance(),
            'integrity_pins': [{'path': str(p), 'bytes': n, 'sha256': h} for p, (n, h) in sorted(pins.checked.items())],
            'counts': {'worlds': 4, 'attempts': 16, 'events': 152, 'completed_events': 151,
                       'zero_tick_refusals': 1, 'producer_physical_successes': 13, 'physical_failures': 3,
                       'physical_success_rows': 1144, 'structural_starts': 456},
            'limitations': ['SHARED_CONTEXT_EXPOSURE_NONUSE_UNPROVABLE_ALL_FOUR_AFTER_CUTOFF',
                            'SEED123_PLACE_JAW_DESTINATION_NOT_CLEAN_USEFUL',
                            'PRE_INTENT_CANONICAL_BOX_FAILURE_AND_ABSENCE_EVIDENCE_RETAINED',
                            'FAILED121_ZERO_TICK_REFUSAL_NO_RETRY', 'FAILED120_123_NATIVE_DESTINATION_GATES',
                            'HASH_JSON_INTEGRITY_DOES_NOT_PROVE_VISUAL_SELECTION_OR_LM_INSPECTION',
                            'MISSING_DISCLOSURE_NEVER_PROVES_NONEXPOSURE',
                            'PRODUCER_HELD_ANCESTRY_NOT_INDEPENDENT_QUALIFICATION',
                            'CONSUMER_CONTENT_AND_NATIVE_ACTION_CHECKS_PENDING'],
            'disclosures': disclosures, 'worlds': plans}


def prepare_handoff(inventory, freeze_path, *, allowed_roots=(), expected_inventory_sha256=HANDOFF_SHA,
                    expected_freeze_sha256=FREEZE_SHA, file_providers=(), provider_roots=()):
    """Return a pointer/count-only plan. Expected hashes must be trusted by caller.

    Additional roots permit pinned source/native FILE HASH reads only. Explicit
    file_providers is a sequence of (exact historical logical path, local file)
    pairs (or a dictionary); duplicates reject. Only the five HISTORICAL_FILES
    already declared in the packet's controls/native header may be mapped, and
    counterpart files must match size/SHA inside explicit provider_roots. Logical
    input paths/bytes stay unchanged; counterpart provenance is separate. There
    is no discovery/fallback, import, loading, execution, replay or admission.
    Tests may explicitly bind synthetic ordinary-file packet hashes.
    """
    try:
        return _prepare(inventory, freeze_path, allowed_roots, expected_inventory_sha256,
                        expected_freeze_sha256, file_providers, provider_roots)
    except (KeyError, TypeError, IndexError, AttributeError, OSError, StopIteration, json.JSONDecodeError):
        # Never echo arbitrary JSON/private field values or raw parser snippets.
        raise ValueError('malformed, incomplete or inaccessible handoff input') from None


def _provider_pair(value):
    pieces = value.split('=', 1)
    if len(pieces) != 2 or not all(pieces):
        raise argparse.ArgumentTypeError('file provider requires LOGICAL=LOCAL')
    return tuple(pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--allow-pin-root', type=Path, action='append', default=[])
    parser.add_argument('--file-provider', type=_provider_pair, action='append', default=[], metavar='LOGICAL=LOCAL')
    parser.add_argument('--allow-provider-root', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(len({str(_logical_path(pair[0])) for pair in args.file_provider}) == len(args.file_provider),
            'duplicate logical CLI file provider')
    output = args.output.absolute()
    scopes = [args.freeze.parent.resolve(), *(p.resolve() for p in args.allow_pin_root),
              *(p.resolve() for p in args.allow_provider_root)]
    require('..' not in output.parts and not output.is_symlink()
            and not any(output.resolve().is_relative_to(p) for p in scopes), 'output overlaps input scope')
    report = prepare_handoff(args.inventory, args.freeze, allowed_roots=args.allow_pin_root,
                             file_providers=args.file_provider, provider_roots=args.allow_provider_root)
    require(output.parent.is_dir(), 'output parent missing')
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    output.chmod(0o644)
    print(json.dumps({'report_sha256': digest(output), 'counts': report['counts'],
                      'qualified_useful_successes': report['qualified_useful_successes'],
                      'admitted': False, 'training_ready_starts': 0}))


if __name__ == '__main__':
    main()
