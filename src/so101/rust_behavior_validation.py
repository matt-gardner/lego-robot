"""Read-only qualification of frozen, completed Rust behavior cohorts.

This replays recorded LM choices for validation, never collects demonstrations or
selects actions. Reports contain counts/hashes, not private poses for a teacher.
Open/rejected/unsafe or unsupported historical packets fail closed rather than
silently dropping attempts. Use a new output directory outside every input root.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import legophys
import mujoco as mj

from so101.rust_behavior_collection import (
    RUBRIC, SCHEMA, completion, consumer_starts, geometry_measurements,
    materialize_sample,
)
from so101.rust_camera_teacher import NATIVE_SHA, diagnostics, relative_position, relative_quaternion
from so101.rust_demonstrations import (
    canonical, capture_state, digest, family_split, runtime_identity,
    validate_transition, write_new,
)
from so101.rust_release_observer import ReleaseObserver


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def inside(root, relative):
    """Disallow accidental validation outside the explicitly frozen input world."""
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), 'input path escapes world root')
    return path


def frozen_worlds(base, freeze):
    if freeze['schema'] == 'rust-lm-behavior-batch-freeze-v1':
        require(freeze['frozen_before_any_world_initialization'] is True, 'population was not prospectively frozen')
        require(freeze['training_ready'] == 0, 'population admission changed')
        worlds = freeze['worlds']
    elif freeze['schema'] == 'rust-lm-independent-batch-population-v1':
        require(freeze['population_fixed_before_any_world_or_outcome'] is True,
                'population was not prospectively frozen')
        worlds = freeze['families']
    else:
        raise ValueError('unsupported population schema')
    require(freeze['native_sha256'] == NATIVE_SHA, 'population native pin changed')
    require(freeze['admitted'] is False, 'population admission changed')
    require(bool(worlds), 'empty frozen population')
    roots = [inside(base, w['root']) for w in worlds]
    require(len(set(roots)) == len(roots), 'duplicate frozen world root')
    require(len({w['seed'] for w in worlds}) == len(worlds), 'duplicate frozen seed')
    return list(zip(worlds, roots, strict=True))


def frozen_family_id(seed, template_sha, part_sha, offset):
    # The producer converts its input to float64 before canonical serialization.
    return hashlib.sha256(canonical(dict(schema=SCHEMA, seed=seed,
        template=template_sha, part=part_sha,
        standby_offset_m=[float(x) for x in offset])).encode()).hexdigest()


def verify_inventory(base, inventory):
    require(bool(inventory), 'empty integrity inventory')
    seen = set()
    for item in inventory:
        path = inside(base, item['path'])
        require(path not in seen, 'duplicate inventory member')
        seen.add(path)
        require(path.stat().st_size == item['bytes'] and digest(path) == item['sha256'],
                f'inventory member changed: {item["path"]}')
    return seen


def prefix_inputs(base, freeze_path, freeze_sha256, worlds, checkpoint):
    """Bind a post-completion prefix to its ORIGINAL prospective population.

    Later commands may append to the original journals, but their existing prefix
    must still match. No new prephysics-freeze claim or whole-world denominator
    is inferred from this deliberately narrower immutable audit inventory.
    """
    require(checkpoint['schema'] == 'rust-lm-postcompletion-prefix-audit-v1', 'unsupported prefix schema')
    ref = checkpoint['original_prospective_population_freeze']
    require(Path(ref['path']).resolve() == freeze_path and ref['sha256'] == freeze_sha256,
            'prefix is not bound to the original prospective freeze')
    required_sources = {'rust_behavior_collection.py', 'rust_camera_teacher.py',
                        'rust_camera_pixel_support.py', 'rust_release_observer.py'}
    controls = checkpoint['control_sources']
    require(len(controls) == len(required_sources) and {Path(c['path']).name for c in controls} == required_sources,
            'prefix control-source population changed')
    for item in controls:
        own = Path(__file__).with_name(Path(item['path']).name)
        require(digest(own) == item['sha256'] and own.stat().st_size == item['bytes'], 'prefix control source mismatch')
    entries = checkpoint['worlds']
    require(len(entries) == len(worlds) and {w['seed'] for w in entries} == {w['seed'] for w, _ in worlds},
            'prefix omits or duplicates a frozen world')
    result, inventory = {}, [ref]
    for spec, root in worlds:
        entry = next(w for w in entries if w['seed'] == spec['seed'])
        original = root / 'teacher-events.jsonl'
        require(Path(entry['original_journal_is_growing_not_pinned_as_immutable']).resolve() == original,
                'prefix journal belongs to another world')
        prefix = entry['immutable_copied_event_prefix']
        path = inside(base, prefix['path'])
        require(path != original and digest(path) == prefix['sha256'] and path.stat().st_size == prefix['bytes'],
                'immutable event prefix changed')
        events = jsonl(path)
        require(bool(events) and len(events) == entry['cutoff_event_count'], 'prefix cutoff count mismatch')
        require([e['decision_id'] for e in events] == list(range(1, len(events) + 1)), 'prefix skipped initial decisions')
        require(events[-1] == entry['last_grasp_event'], 'prefix terminal event changed')
        # Read only the bounded initial lines; a concurrently appended suffix is
        # outside this audit and is never misreported as immutable or qualified.
        with original.open() as stream:
            actual = [json.loads(stream.readline()) for _ in events]
        require(actual == events, 'original journal prefix was rewritten')
        files = entry['inventory']
        members = {inside(base, f['path']) for f in files}
        require(all(p.is_relative_to(root) for p in members) and original not in members,
                'prefix inventory includes another world or mutable journal')
        folders = sorted(p for p in members if p.name == 'command.json' and p.parent.parent == root)
        require(bool(folders) and [p.parent.name for p in folders] ==
                [f'command-{i:03d}' for i in range(1, len(folders) + 1)], 'prefix skipped initial commands')
        scene = load(root / 'scene.json')
        needed = {root / 'scene.json', root / 'family-freeze.json', root / 'model.xml',
                  inside(root, scene['initial_snapshot']['path'])}
        for p in folders:
            needed.update(f for f in p.parent.rglob('*') if f.is_file())
        for event in events:
            directory = root / f'decision-{event["decision_id"]:03d}'
            needed.update(f for f in directory.rglob('*') if f.is_file())
            needed.update({directory / 'decision.json', directory / 'result.json',
                           inside(root, event['frames']), inside(root, event['snapshot'])})
        for index in range(len(events) + 1):
            frame = f'observation-{index:03d}'
            metadata = root / f'{frame}.json'
            obs = load(metadata)
            needed.update({metadata, inside(root, obs['wrist']), inside(root, obs['depth']),
                           inside(root, obs['overview'])})
            needed.update(p for p in root.glob(frame + '*') if p.is_file())
        require(needed <= members, 'prefix consumed input absent from pinned inventory')
        result[spec['seed']] = dict(events_path=path, command_paths=folders)
        inventory.extend(files)
        inventory.append(prefix)
    return result, inventory


def verify_contract(folder, rows, command, qualification):
    expected_consumer = consumer_starts(rows, [qualification['status'] == 'success'] * len(rows))
    require(qualification['consumer'] == expected_consumer, 'consumer eligibility/count changed')
    contracts = sorted(folder.glob('consumer-contract*/contract.json'))
    if qualification['status'] != 'success':
        require(not contracts, 'nonpositive command has a positive consumer export')
        return 0
    require(len(contracts) == 1, 'successful command needs exactly one consumer export')
    path = contracts[0]
    contract = load(path)
    require(contract['admitted'] is False and contract['training_ready_starts'] == 0,
            'consumer admission changed')
    require(contract['review_pngs_used'] is False, 'review PNG substituted for training RGB')
    require(contract['history_steps'] == 4 and contract['action_targets'] == 50, 'consumer horizon changed')
    require(contract['qualification']['sha256'] == digest(folder / 'qualification.json'), 'export qualification pin changed')
    require(contract['command']['sha256'] == digest(folder / 'command.json'), 'export command pin changed')
    require(contract['source_scene']['sha256'] == command['source_scene_sha256'], 'export scene pin changed')
    samples_path = inside(path.parent, contract['samples']['path'])
    require(digest(samples_path) == contract['samples']['sha256'], 'consumer samples changed')
    samples = jsonl(samples_path)
    starts = expected_consumer['starts']
    require(len(samples) == contract['structural_full50_starts'] == len(starts), 'sample count changed')
    for sample, index in zip(samples, starts, strict=True):
        expected = materialize_sample(rows, index)
        expected.update(command=command['command'], family_id=command['family_id'], split=command['split'])
        require(sample == expected, 'consumer history/prior commands/full50 targets changed')
    return len(starts)


def replay_rows(world, observer, scene, rows, decisions, events, snapshot_loader=None):
    """Compare every tick/state; preserve cross-instance serialization differences.

    Collection restores the original saved world between CLI decisions. A newly
    serialized independent world is not assumed to be a canonical byte encoding.
    Same-instance before/after observer bytes, in contrast, must remain identical.
    """
    ticks = release_ticks = hold_ticks = 0
    snapshot_comparisons = []
    current = None
    prior_target = None
    for ordinal, row in enumerate(rows):
        require(capture_state(world) == row['pre'], 'native pre-state mismatch')
        decision_id = row['decision_id']
        decision = decisions[decision_id]
        if decision_id != current:
            if decision['skill'] == 'hold':
                world.configure_settlement(1., .0001)
                require(prior_target is not None, 'hold has no actual preceding command')
            current = decision_id
        target = row['action']['joint_targets_rad']
        if decision['skill'] == 'hold':
            require(target == prior_target, 'verification hold changes previous command')
        evidence = row['diagnostics']['tick_evidence']
        require(len(evidence) == row['action']['ticks'] == row['diagnostics']['native_ticks_checked'],
                'native evidence length mismatch')
        world.control(target)
        for entry in evidence:
            world.step(1)
            ticks += 1
            diag = diagnostics(world, scene['target_body_id'])
            body = world.poses()[scene['mapping']['body_ids'].index(scene['target_body_id'])]
            arm = world.arm_poses()[4]
            require(world.tick == entry['tick'], 'native tick mismatch')
            require(entry['target_body_id'] == scene['target_body_id'], 'target evidence identity changed')
            require(entry['native_command_input_rad'] == target, 'native command evidence changed')
            for key in ('jaw_loads_n', 'max_overlap_m', 'max_static_overlap_m'):
                require(diag[key] == entry[key], f'native diagnostic mismatch: {key}')
            require(body[2] == entry['target_z_m'], 'native target height mismatch')
            require(relative_position(body, arm) == entry['relative_position_m'], 'native relative position mismatch')
            require(relative_quaternion(body, arm) == entry['relative_quaternion_wxyz'], 'native relative orientation mismatch')
            if 'release_geometry' in entry:
                before = bytes(world.save())
                require(observer.measure(capture_state(world)) == entry['release_geometry'], 'release geometry mismatch')
                require(bytes(world.save()) == before, 'read-only observer changed native world')
                release_ticks += 1
            if decision['skill'] == 'hold':
                require('release_geometry' in entry, 'verification hold missing native release geometry')
                hold_ticks += 1
        require(capture_state(world) == row['post'], 'native post-state mismatch')
        prior_target = target
        if ordinal + 1 == len(rows) or rows[ordinal + 1]['decision_id'] != decision_id:
            event = events[decision_id]
            if decision['skill'] == 'hold':
                require(world.settlement() == event['settlement'], 'whole-world settlement mismatch')
            replay_sha = hashlib.sha256(bytes(world.save())).hexdigest()
            snapshot_comparisons.append(dict(decision_id=decision_id,
                original_sha256=event['snapshot_sha256'], replay_sha256=replay_sha,
                bytes_identical=replay_sha == event['snapshot_sha256']))
            if snapshot_loader is not None:
                # Match _load's actual CLI boundary, including restore's native
                # settlement lifecycle. Never reset from measured joint state.
                restored = snapshot_loader(event)
                require(capture_state(restored) == capture_state(world), 'saved decision snapshot state mismatch')
                world = restored
    return world, dict(native_ticks=ticks, release_geometry_ticks=release_ticks,
                       constant_hold_ticks=hold_ticks, snapshot_byte_comparisons=snapshot_comparisons)


def validate_world(spec, root, freeze, events_path=None, command_paths=None):
    scene = load(root / 'scene.json')
    require(scene['schema'] == scene['collection_contract'] == SCHEMA, 'not a v2 behavior world')
    source = freeze.get('source_commit', freeze.get('producer_commit'))
    offset = spec.get('independent_standby_offset_m', freeze.get('standby_offset_m'))
    require(source is not None and offset is not None, 'incomplete original population freeze')
    require(scene['source_commit'] == source, 'world source commit changed')
    require(scene['physics']['native_sha256'] == NATIVE_SHA, 'world native pin changed')
    require(scene['admitted'] is False, 'scene admission changed')
    require(scene['seed'] == spec['seed'] and scene['standby_offset_m'] == offset, 'world differs from freeze')
    family = load(root / 'family-freeze.json')
    require(digest(root / 'family-freeze.json') == scene['family_freeze_sha256'], 'family freeze changed')
    require(family['part_id'] == spec['part_id'] and family['rubric'] == RUBRIC, 'part/rubric changed')
    require(family['frozen_before_world_initialization'] is True, 'family not prospectively frozen')
    identity = frozen_family_id(spec['seed'], scene['source_robot_template_sha256'],
                                family['part_sha256'], offset)
    require(identity == family['family_id'] == scene['family_id'], 'family identity mismatch')
    split = family_split([dict(episode_id='scene', family_id=identity)])
    expected_split = 'validation' if split['episodes']['validation'] else 'train'
    require(scene['frozen_family_split'] == family['split'] == expected_split, 'family split reassigned')
    for path_key, sha_key in [('scene_xml_path', 'scene_xml_sha256'),
                              ('source_part_manifest', 'source_part_manifest_sha256'),
                              ('source_robot_template', 'source_robot_template_sha256')]:
        require(digest(Path(scene[path_key])) == scene[sha_key], 'source geometry input changed')
    require(scene['producer_sha256'] == digest(Path(__file__).with_name('rust_behavior_collection.py')),
            'producer source mismatch; use the corresponding historical validator explicitly')
    teacher_sha = digest(Path(__file__).with_name('rust_camera_teacher.py'))
    require(scene['wrapper_sha256'] == teacher_sha, 'teacher source mismatch')
    require(not scene.get('continuation_parent'), 'continuation ancestry needs a separately qualified adapter')
    events = jsonl(events_path or root / 'teacher-events.jsonl')
    require(bool(events) and all(e['status'] == 'completed' for e in events),
            'open/rejected/unsafe packets require explicit extended validation, not omission')
    by_id = {e['decision_id']: e for e in events}
    require(len(by_id) == len(events), 'duplicate event ID')
    folders = command_paths if command_paths is not None else sorted(root.glob('command-*/command.json'))
    require(bool(folders) and all((p.parent / 'qualification.json').exists() for p in folders), 'open command in cohort')
    initial = inside(root, scene['initial_snapshot']['path'])
    require(digest(initial) == scene['initial_snapshot']['sha256'], 'initial snapshot changed')
    world = legophys.World.restore(initial.read_bytes())
    require(capture_state(world) == scene['initial_state'], 'initial snapshot/state mismatch')
    model = mj.MjModel.from_xml_path(scene['scene_xml_path'])
    observer = ReleaseObserver(model, mj.MjData(model), scene['mapping'], scene['target_body_name'])
    results = []
    event_cursor = 0
    previous_end = scene['initial_state']
    previous_qualification = None
    image_count = 0
    for ordinal, path in enumerate(folders):
        command, q = load(path), load(path.parent / 'qualification.json')
        require(command['first_event'] == event_cursor, 'omitted or overlapping command events')
        stop = load(folders[ordinal + 1])['first_event'] if ordinal + 1 < len(folders) else len(events)
        selected = events[event_cursor:stop]
        require(bool(selected), 'empty command')
        require(command['source_scene_sha256'] == digest(root / 'scene.json'), 'command scene pin changed')
        require(command['rubric'] == RUBRIC and q['command_sha256'] == digest(path), 'command/rubric changed')
        require(q['qualifier_source_sha256'] == scene['producer_sha256'], 'qualifier source changed')
        require(command['family_id'] == q['family_id'] == identity and command['split'] == q['split'] == expected_split,
                'command family/split changed')
        require(q['status'] in ('success', 'failed', 'unresolved'), 'unsupported outcome')
        require(q['admitted'] is False and q['generic_full_task_force_grade'] is False
                and q['calibrated_force_grade'] == 'unresolved', 'admission/force claim changed')
        require(q['requested_decisions'] == q['executed_decisions'] == len(selected) and q['rejected_decisions'] == 0,
                'attempt decision denominator changed')
        expected_sources = [dict(path=e['frames'], sha256=digest(inside(root, e['frames']))) for e in selected]
        require(q['source_frames'] == expected_sources, 'source tape list/hash changed')
        rows = []
        decisions = {}
        for event in selected:
            d = load(root / f'decision-{event["decision_id"]:03d}' / 'decision.json')
            decisions[event['decision_id']] = d
            require(d['source_sha256'] == teacher_sha and bool(d['public_reason'].strip()), 'decision source/reason changed')
            if d['arguments'].get('record_release_geometry'):
                require(d['release_observer_source_sha256'] == digest(Path(__file__).with_name('rust_release_observer.py')),
                        'release observer source changed')
            require(d.get('selected_rgbd_support') is None, 'optional historical support needs explicit versioned validation')
            obs = load(root / f'{event["observed_frame_id"]}.json')
            require(digest(inside(root, obs['wrist'])) == obs['wrist_sha256'] == d['observed_wrist_sha256'], 'fresh wrist pin changed')
            require(d['observed_frame_id'] == obs['frame_id'], 'decision observed frame mismatch')
            image_count += 1
            tape = jsonl(inside(root, event['frames']))
            require(bool(tape) and all(r['decision_id'] == event['decision_id'] for r in tape), 'decision tape mismatch')
            require(tape[0]['pre']['tick'] == obs['tick'], 'observed state is stale')
            require(digest(inside(root, event['snapshot'])) == event['snapshot_sha256'], 'decision snapshot changed')
            for row in tape:
                validate_transition(row, scene['mapping'], rows[-1]['post'] if rows else previous_end)
                if command['command']['phrase'] == 'push':
                    require(all('release_geometry' in e for e in row['diagnostics']['tick_evidence']), 'PUSH lacks native no-lift evidence')
                rows.append(row)
        require(len(rows) == q['state_action_transitions'], 'row count changed')
        require(rows[0]['pre'] == previous_end and rows[0]['pre']['tick'] == command['start_tick'], 'command state ancestry mismatch')
        phrase = command['command']['phrase']
        require(q['phrase'] == phrase, 'qualification command phrase changed')
        hold = command.get('initial_hold_evidence')
        if phrase == 'place':
            require(previous_qualification is not None and previous_qualification['phrase'] == 'grasp'
                    and previous_qualification['status'] == 'success', 'PLACE lacks immediately preceding qualified GRASP')
            require(hold and Path(hold['path']).resolve() == (folders[ordinal - 1].parent / 'qualification.json').resolve()
                    and digest(Path(hold['path'])) == hold['sha256'], 'PLACE held-state evidence changed')
        measured = geometry_measurements(root, rows, scene, command)
        measured['initial_hold_verified'] = bool(hold and digest(Path(hold['path'])) == hold['sha256'])
        require(measured == q['measurements'], 'compiled geometry/FK/raster measurements differ')
        outcome = completion(phrase, rows, measured, command['destination_world_m'],
            q['checks']['fresh_lm_terminal_image_confirmed'], command.get('view_goal'))
        require(outcome['status'] == q['status'] and outcome['checks'] == q['checks'], 'completion outcome/check mismatch')
        terminal = load(root / f'{q["terminal_image"]["frame_id"]}.json')
        require(terminal['frame_id'] == selected[-1]['next_frame_id'] and terminal['tick'] == rows[-1]['post']['tick'], 'terminal frame mismatch')
        require(digest(inside(root, terminal['wrist'])) == terminal['wrist_sha256'] == q['terminal_image']['sha256'], 'terminal image changed')
        world, counts = replay_rows(world, observer, scene, rows, decisions, by_id,
            snapshot_loader=lambda event: legophys.World.restore(inside(root, event['snapshot']).read_bytes()))
        if phrase != 'view':
            require(counts['constant_hold_ticks'] >= 2000, 'missing sustained verification hold')
        starts = verify_contract(path.parent, rows, command, q)
        result = dict(world=root.name, command=path.parent.name, phrase=phrase, status=q['status'],
            decisions=len(selected), rows=len(rows), structural_starts=starts,
            qualification_sha256=digest(path.parent / 'qualification.json'),
            false_checks=[k for k, v in q['checks'].items() if v is False], **counts)
        results.append(result)
        print(json.dumps(result), flush=True)
        previous_end = rows[-1]['post']
        previous_qualification = q
        event_cursor = stop
    return dict(world=root.name, family_id=identity, split=expected_split,
                decision_image_pins=image_count, commands=results)


def validate_cohort(base, freeze_path, freeze_sha256, inventory_path, inventory_sha256, output):
    freeze_path, inventory_path = freeze_path.resolve(), inventory_path.resolve()
    require(digest(freeze_path) == freeze_sha256, 'population freeze hash mismatch')
    require(digest(inventory_path) == inventory_sha256, 'inventory hash mismatch')
    freeze, checkpoint = load(freeze_path), load(inventory_path)
    worlds = frozen_worlds(base.resolve(), freeze)
    require(not output.exists() and all(not output.resolve().is_relative_to(root) for _, root in worlds),
            'output must be new and outside all input worlds')
    prefixes = {}
    if isinstance(checkpoint, dict):
        prefixes, inventory = prefix_inputs(base.resolve(), freeze_path, freeze_sha256, worlds, checkpoint)
    else:
        inventory = checkpoint
    members = verify_inventory(base.resolve(), inventory)
    if not prefixes:
        for _, root in worlds:
            # Whole-world mode must not silently omit collection inputs.
            expected = {p.resolve() for p in root.rglob('*') if p.is_file()
                        and not any('handoff' in parent.name for parent in p.relative_to(root).parents)}
            require(expected <= members, 'collection file missing from pinned inventory')
    identity = runtime_identity()
    require(identity['native_sha256'] == NATIVE_SHA and identity['package_version'] == '0.4.0', 'wrong native runtime')
    with ExitStack() as stack:
        for name in ('mj_step', 'mj_step1', 'mj_step2'):
            stack.enter_context(patch.object(mj, name, side_effect=ValueError('MuJoCo dynamics forbidden')))
        results = [validate_world(spec, root, freeze, **prefixes.get(spec['seed'], {})) for spec, root in worlds]
    require(digest(freeze_path) == freeze_sha256 and digest(inventory_path) == inventory_sha256, 'input manifest changed during validation')
    verify_inventory(base.resolve(), inventory)
    if prefixes:
        prefix_inputs(base.resolve(), freeze_path, freeze_sha256, worlds, checkpoint)
    commands = [c for world in results for c in world['commands']]
    report = dict(schema='rust-behavior-cohort-independent-replay-v1',
        population_scope=('explicit completed prefixes, NOT whole live worlds/global denominator' if prefixes
                          else 'all completed commands in every frozen world'),
        original_prospective_freeze_schema=freeze['schema'],
        completed_prefix_event_counts=({str(w['seed']): w['cutoff_event_count'] for w in checkpoint['worlds']}
                                       if prefixes else None),
        population_freeze_sha256=freeze_sha256, inventory_sha256=inventory_sha256,
        validator_source_sha256=digest(Path(__file__)), runtime=identity, worlds=results,
        attempts=len(commands), outcomes=dict(Counter(c['status'] for c in commands)),
        command_outcomes={p: dict(Counter(c['status'] for c in commands if c['phrase'] == p))
                          for p in ('view', 'grasp', 'place', 'push')},
        rows=sum(c['rows'] for c in commands), positive_rows=sum(c['rows'] for c in commands if c['status'] == 'success'),
        native_ticks=sum(c['native_ticks'] for c in commands), structural_starts=sum(c['structural_starts'] for c in commands),
        files_rehashed_before_and_after=len(members), training_ready_starts=0, admitted=False,
        limitations=['Exact replay of recorded LM choices is validation, not newly collected scripted data.',
            'Image hashes do not prove LM inspection/nonexposure; intermediate inspection remains tool-history provenance.',
            'Geometry qualification is not calibrated forces, hardware reliability, learned sorting or generalization.',
            'Review PNGs are not live original-quality training RGB; sensor/consumer integration/admission remain pending.',
            'Prefixes exclude only an explicitly declared later suffix; reported attempts cover that prefix, never whole live worlds or the global denominator. Original copied-prefix equality is checked before and after.',
            'Open/rejected/unsafe/continuation/optional-support packets inside the selected scope require explicit adapters; never silently excluded.',
            'Independent cross-instance snapshot-byte differences are explicitly retained, not claimed canonical/identical or causally explained; exact original snapshot hashes/restored portable states and actual CLI boundaries are verified.'])
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / 'validation.json', report)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--freeze', type=Path, required=True)
    p.add_argument('--freeze-sha256', required=True)
    p.add_argument('--inventory', type=Path, required=True)
    p.add_argument('--inventory-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv)
    report = validate_cohort(a.base, a.freeze, a.freeze_sha256, a.inventory, a.inventory_sha256, a.output)
    print(json.dumps({k: v for k, v in report.items() if k != 'worlds'}, indent=2))


if __name__ == '__main__':
    main()
