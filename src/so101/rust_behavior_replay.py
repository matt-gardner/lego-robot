"""Versioned EXACT007 native-audit orchestration; native backend is DEFERRED.

Importing this module, building source plans and running mocked tests uses only
stdlib and pure file helpers. --execute-native is a SEPARATELY AUTHORIZED future
operation, never implied by a source plan/mock PASS. File providers are HASH
sources only and are NEVER imported/executed as runtime modules. No collection,
MuJoCo dynamics, modified source gates, native reset policy or admission here.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import math
from pathlib import Path
import struct

from so101.rust_behavior_contract import (Inputs, ContentError, canonical, digest,
                                         load, records, safe, pin_shape, LIMITATIONS)

NATIVE_SHA = 'a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177'
LEGACY_SHA = 'ca576d29b7a8ce1ad915143465354213aef7590c3b5fa8870f04193ffe1f7cb0'
CONTROL_NAMES = ('rust_behavior_collection.py', 'rust_camera_teacher.py',
                 'rust_camera_pixel_support.py', 'rust_release_observer.py')
SOURCE = 'a03742c41d66f5de1690b489ce0057369d39e41c'
TOLERANCE = 1e-10
CHECK_NAMES = frozenset(('native_tick_geometry_safe fresh_lm_terminal_image_confirmed target_visible '
    'target_inside_image active_camera_motion prospective_goal_frozen meaningful_goal_initially_unmet '
    'requested_framing_achieved lift_10mm sustained_geometric_air_gap bilateral_solver_contact '
    'relative_position_stable native_tick_air_gap_verified destination_measured at_destination '
    'resting_at_end object_moved_5mm no_lift started_held_off_table released_on_table '
    'released_from_both_jaws all_decisions_completed').split())


def need(ok, code):
    if not ok:
        raise ContentError(code)


def full_pin(path, sha=None):
    path = Path(path)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha or digest(path)}


def projected(inputs, item):
    return inputs.projected(inputs.bind(item))


def scalar(value):
    need(type(value) in (int, float) and math.isfinite(value), 'PUBLIC_MATH_SCALAR')
    return float(value)


def vec(value, length):
    need(isinstance(value, list) and len(value) == length, 'PUBLIC_MATH_VECTOR')
    return [scalar(v) for v in value]


def close_vector(actual, expected):
    need(len(actual) == len(expected) and all(math.isclose(scalar(a), scalar(b), rel_tol=0., abs_tol=TOLERANCE)
                                            for a, b in zip(actual, expected)), 'PUBLIC_SUPPORT_MATH_MISMATCH')


def npy_scalar(path, width, height, x, y):
    """Strict ordinary NPY float32/64 scalar reader; no NumPy/pickle/native code."""
    with Path(path).open('rb') as stream:
        need(stream.read(6) == b'\x93NUMPY', 'DEPTH_FORMAT_UNSUPPORTED')
        version = stream.read(2)
        need(version in (b'\x01\x00', b'\x02\x00'), 'DEPTH_FORMAT_UNSUPPORTED')
        n = 2 if version[0] == 1 else 4
        raw = stream.read(n); need(len(raw) == n, 'DEPTH_HEADER_TRUNCATED')
        length = int.from_bytes(raw, 'little'); need(0 < length < 65536, 'DEPTH_HEADER_UNSUPPORTED')
        try: header = ast.literal_eval(stream.read(length).decode('latin1'))
        except (ValueError, SyntaxError, UnicodeError): raise ContentError('DEPTH_HEADER_UNSUPPORTED') from None
        need(set(header) == {'descr', 'fortran_order', 'shape'} and header['fortran_order'] is False
             and header['shape'] == (height, width), 'DEPTH_SHAPE_UNSUPPORTED')
        formats = {'<f4': ('<f', 4), '<f8': ('<d', 8)}
        need(header['descr'] in formats, 'DEPTH_DTYPE_UNSUPPORTED')
        fmt, size = formats[header['descr']]; start = stream.tell()
        need(Path(path).stat().st_size == start + width*height*size, 'DEPTH_LENGTH_MISMATCH')
        stream.seek(start + (y*width+x)*size)
        return scalar(struct.unpack(fmt, stream.read(size))[0])


def historical_support(inputs, root, command_path, decision, tick, controls):
    """Historical binding/public math only; NEVER live validate_support/write_new."""
    support_ref = decision.get('selected_rgbd_support')
    argument_ref = decision['arguments'].get('selected_rgbd_support')
    need(bool(support_ref) == bool(argument_ref), 'SUPPORT_ARGUMENT_RELATION')
    if not support_ref: return None
    need(set(support_ref) == {'path', 'sha256', 'schema'}
         and support_ref['schema'] == 'lm-selected-rgbd-action-support-v3', 'HISTORICAL_SUPPORT_SCHEMA')
    sp = safe(root / support_ref['path'], (root,))
    need(sp == safe(root / argument_ref, (root,)), 'SUPPORT_ARGUMENT_RELATION')
    inputs.bind(full_pin(sp, support_ref['sha256']), (root,)); support = load(sp)
    frame = decision['observed_frame_id']; mp = root / (frame+'.json')
    inputs.bind(full_pin(mp, support['source_metadata_sha256']), (root,)); meta = load(mp)
    need(support['schema'] == support_ref['schema'] and support['source_frame'] == meta['frame_id'] == frame
         and support['native_tick'] == meta['tick'] == tick and support['time_s'] == meta['time_s'], 'HISTORICAL_SUPPORT_STALE')
    need(support['source_sha256'] == controls['rust_camera_pixel_support.py']
         and support['motor_action_chosen'] is False and support['dynamics_advanced'] is False, 'HISTORICAL_SUPPORT_SOURCE')
    wrist = safe(root/meta['wrist'], (root,)); depth = safe(root/meta['depth'], (root,))
    inputs.bind(full_pin(wrist, support['source_wrist_sha256']), (root,)); inputs.bind(full_pin(depth, support['depth_sha256']), (root,))
    need(meta['wrist_sha256'] == decision['observed_wrist_sha256'] == support['source_wrist_sha256'], 'HISTORICAL_SUPPORT_WRIST')
    ref = support['frozen_destination_command']
    need(set(ref) == {'path', 'sha256'} and safe(ref['path'], (root,)) == command_path, 'HISTORICAL_SUPPORT_COMMAND')
    inputs.bind(full_pin(command_path, ref['sha256']), (root,)); command = load(command_path)
    pixel = support['selected_visible_object_pixel_xy']; center = support['sample_center_uv_px']; camera = meta['camera']
    width, height = camera['width'], camera['height']
    need(type(width) is int and type(height) is int and width > 0 and height > 0
         and isinstance(pixel, list) and len(pixel) == 2 and all(type(v) is int for v in pixel)
         and 0 <= pixel[0] < width and 0 <= pixel[1] < height
         and center == [pixel[0]+.5, pixel[1]+.5], 'HISTORICAL_PIXEL_CENTER')
    distance = npy_scalar(depth, width, height, *pixel)
    need(.01 <= distance <= .4 and distance == support['selected_visible_object_pixel_depth_m'], 'HISTORICAL_DEPTH_VALUE')
    k = [vec(row, 3) for row in camera['intrinsic_matrix']]; need(len(k) == 3 and k[0][0] > 0 and k[1][1] > 0, 'PUBLIC_CALIBRATION')
    position, right, up, forward = (vec(camera[key], 3) for key in ('position_m', 'right', 'up', 'forward'))
    x, y = (center[0]-k[0][2])/k[0][0], -(center[1]-k[1][2])/k[1][1]
    point = [position[j] + distance*(x*right[j] + y*up[j] + forward[j]) for j in range(3)]
    destination = vec(command['destination_world_m'], 3)
    close_vector(support['destination_minus_selected_surface_world_m'], [destination[j]-point[j] for j in range(3)])
    relative = [destination[j]-position[j] for j in range(3)]
    dot = lambda axis: sum(relative[j]*axis[j] for j in range(3))
    optical = dot(forward); need(abs(optical) > 1e-12, 'PUBLIC_PROJECTION_SINGULAR')
    close_vector([support['destination_optical_depth_m']], [optical])
    close_vector(support['destination_projected_uv_px'], [k[0][0]*dot(right)/optical+k[0][2], -k[1][1]*dot(up)/optical+k[1][2]])
    return {'support': inputs.projected(sp), 'metadata': inputs.projected(mp), 'wrist': inputs.projected(wrist),
            'depth': inputs.projected(depth), 'frozen_command': inputs.projected(command_path),
            'historical_public_math': 'VERIFIED_NO_LIVE_GATE_OR_WRITE', 'absolute_tolerance_m_px': TOLERANCE}


def build_source_plan(preparation_pin, content_pin, *, allowed_roots):
    """Readonly source/pin/public-math planning. NO backend/native calls."""
    try:
        inputs = Inputs(allowed_roots); pp = inputs.bind(preparation_pin); cp = inputs.bind(content_pin)
        prepared, content = load(pp), load(cp)
        need(prepared['schema'] == 'rust-lm-batch007-readonly-preparation-plan-v1'
             and content['schema'] == 'rust-lm-batch007-pure-consumer-content-audit-v1'
             and content['content_integrity'] == 'PASS' and content['preparation_plan'] == inputs.projected(pp), 'AUDIT_INPUT_BINDING')
        for record in (prepared, content):
            need(record['qualified_useful_successes'] == 'UNASSESSED_NOT_COMPUTED'
                 and record['admitted'] is False and record['training_ready_starts'] == 0, 'AUDIT_PROMOTION_REJECTED')
        need(prepared['limitations'] == content['inherited_preparation_limitations'] == list(LIMITATIONS), 'LIMITATION_POPULATION')
        for item in content['input_pins']: inputs.bind(item)
        registry = {Path(item['path']): item for item in prepared['integrity_pins']}
        need(len(registry) == len(prepared['integrity_pins']), 'DUPLICATE_PREPARATION_PIN')
        def bind(path, sha=None):
            path = Path(path); need(path in registry, 'UNPINNED_SOURCE_INPUT')
            item = registry[path]; pin_shape(item); need(sha is None or item['sha256'] == sha, 'SOURCE_REFERENCE_HASH')
            return inputs.bind(item)
        controls = {}
        for name in CONTROL_NAMES:
            logical = Path('/workspace/lego-data-scale/src/so101')/name
            need(logical in registry, 'HISTORICAL_CONTROL_PIN_MISSING'); pin_shape(registry[logical])
            controls[name] = registry[logical]['sha256']
        need(prepared['source_head'] == SOURCE and len(prepared['worlds']) == 4 and len(content['commands']) == 16, 'EXACT007_SCOPE')
        worlds = []; completed = refused = rows_total = support_count = 0
        for wi, world in enumerate(prepared['worlds']):
            need(world['root'] == f'seed-{120+wi}' and len(world['ordered_commands']) == 4, 'WORLD_COMMAND_POPULATION')
            original_journal=Path(world['original_journal_is_mutable_not_pinned'])
            root = original_journal.parent
            prefix_path=inputs.bind(world['immutable_event_prefix'])
            need(prefix_path!=original_journal, 'JOURNAL_PREFIX_ALIAS')
            # Original journal remains appendable in principle; this exact stopped
            # audit binds its CURRENT bytes to the separately immutable full copy.
            journal_path=inputs.bind({'path':str(original_journal),'bytes':world['immutable_event_prefix']['bytes'],
                                     'sha256':world['immutable_event_prefix']['sha256']})
            need(journal_path.read_bytes()==prefix_path.read_bytes(), 'JOURNAL_STOPPED_COPY_MISMATCH')
            journal_events=list(records(journal_path))
            scene_path = bind(root/'scene.json'); scene = load(scene_path)
            need(not scene.get('continuation_parent') and scene['physics']['native_sha256'] == NATIVE_SHA
                 and root.name==world['root'] and scene['seed']==120+wi
                 and scene['family_id']==world['family_id'] and scene['frozen_family_split']==world['split']
                 and scene['source_commit']==SOURCE, 'UNSUPPORTED_CONTINUATION_OR_NATIVE')
            initial = scene['initial_snapshot']; initial_path = bind(root/initial['path'], initial['sha256'])
            for key, sha_key in (('scene_xml_path', 'scene_xml_sha256'), ('source_part_manifest', 'source_part_manifest_sha256'), ('source_robot_template', 'source_robot_template_sha256')):
                path = safe(scene[key], inputs.roots); inputs.bind(full_pin(path, scene[sha_key]))
            for asset in scene.get('scene_assets', []):
                need(set(asset) == {'path', 'sha256'}, 'SCENE_ASSET_PIN_FIELDS')
                path = safe(asset['path'], inputs.roots); inputs.bind(full_pin(path, asset['sha256']))
            tick = scene['initial_state']['tick']; last_safe = inputs.projected(initial_path); commands = []; covered = []
            by_id = {e['decision_id']: e for e in world['ordered_events']}
            need(list(by_id) == list(range(1, len(by_id)+1))
                 and [e['decision_id'] for e in journal_events]==list(by_id), 'EVENT_ORDER')
            for ci, entry in enumerate(world['ordered_commands'], 1):
                report = content['commands'][wi*4+ci-1]
                command_path = bind(entry['command_pin']['path'], entry['command_pin']['sha256'])
                q_path = bind(entry['qualification_pin']['path'], entry['qualification_pin']['sha256'])
                command, q = load(command_path), load(q_path)
                need(q['status'] in ('success','failed','unresolved')
                     and q['status']==entry['producer_physical_status']==report['producer_physical_status']
                     and q['qualifier_source_sha256']==controls['rust_behavior_collection.py'], 'PRODUCER_OUTCOME_SOURCE')
                need(report['command'] == inputs.projected(command_path) and report['qualification'] == inputs.projected(q_path)
                     and report['world_ordinal'] == wi and report['command_ordinal'] == ci
                     and entry['command'] == ci and entry['phrase'] == ('view','grasp','place','push')[ci-1], 'CONTENT_COMMAND_BINDING')
                need(command['start_tick'] == tick and command['source_scene_sha256'] == inputs.projected(scene_path)['sha256']
                     and command['family_id']==q['family_id']==scene['family_id']
                     and command['split']==q['split']==scene['frozen_family_split']
                     and command['command']['phrase']==q['phrase']==entry['phrase']
                     and report['scene']==inputs.projected(scene_path), 'COMMAND_BOUNDARY')
                events = []; command_rows = command_ticks = release_ticks = hold_ticks = 0
                for identifier in entry['ordered_event_ids']:
                    covered.append(identifier); ep = by_id[identifier]
                    dp = bind(ep['decision']['path'], ep['decision']['sha256']); rp = bind(ep['result']['path'], ep['result']['sha256'])
                    decision, event = load(dp), load(rp)
                    need(event==journal_events[identifier-1], 'RESULT_ORIGINAL_JOURNAL_MISMATCH')
                    need(ep['kind']==event['status'] and ep['start_tick']==tick
                         and ep['safe_snapshot_before']==last_safe
                         and event['decision_id'] == identifier and decision['input_state_tick'] == tick
                         and decision['observed_frame_id'] == event['observed_frame_id']
                         and decision['source_sha256'] == controls['rust_camera_teacher.py'], 'DECISION_SOURCE_OR_BOUNDARY')
                    mp = bind(root/(decision['observed_frame_id']+'.json')); meta = load(mp)
                    need(meta['tick'] == tick and meta['frame_id'] == decision['observed_frame_id'], 'OBSERVATION_STALE')
                    bind(root/meta['wrist'], decision['observed_wrist_sha256'])
                    support = historical_support(inputs, root, command_path, decision, tick, controls)
                    support_count += int(support is not None)
                    out = {'decision_id': identifier, 'kind': event['status'], 'decision': inputs.projected(dp),
                           'result': inputs.projected(rp), 'start_tick': tick, 'safe_snapshot_before': last_safe,
                           'frames': None, 'snapshot_after': None, 'historical_support': support,
                           'rows': 0, 'native_ticks': 0, 'release_ticks': 0, 'hold_ticks': 0}
                    if event['status'] == 'completed':
                        fp = bind(root/event['frames']); need(ep['frames'] == inputs.projected(fp), 'FRAME_EVENT_BINDING')
                        need(fp == root/f'decision-{identifier:03d}/frames.jsonl', 'FRAME_EVENT_BINDING')
                        for row in records(fp):
                            n = row['action']['ticks']; evidence = row['diagnostics']['tick_evidence']
                            need(row['decision_id'] == identifier and row['pre']['tick'] == tick
                                 and type(n) is int and n > 0 and len(evidence) == n
                                 and row['diagnostics']['native_ticks_checked'] == n
                                 and row['post']['tick'] == tick+n, 'RECORDED_TICK_EVIDENCE')
                            tick += n; out['rows'] += 1; out['native_ticks'] += n
                            out['release_ticks'] += sum('release_geometry' in value for value in evidence)
                            if decision['skill'] == 'hold': out['hold_ticks'] += n
                        need(out['rows'] > 0 and event['tick'] == tick, 'COMPLETED_BOUNDARY')
                        snapshot = bind(root/event['snapshot'], event['snapshot_sha256'])
                        need(snapshot == root/f'decision-{identifier:03d}/after.snapshot04', 'SNAPSHOT_SOURCE')
                        last_safe = inputs.projected(snapshot)
                        out.update(frames=inputs.projected(fp), snapshot_after=last_safe); completed += 1
                    else:
                        need(wi == 1 and ci == 4 and identifier == 34 and event['status'] == 'rejected_before_motion'
                             and event['native_ticks_executed'] == 0 and event['tick'] == tick
                             and not any(k in event for k in ('frames','snapshot','next_frame_id')),
                             'UNSUPPORTED_REFUSAL_OR_UNSAFE_EVENT')
                        refused += 1
                    need(ep['end_tick']==tick and ep['snapshot_after']==out['snapshot_after']
                         and ep['frames']==out['frames'], 'PREPARATION_SAFE_BOUNDARY_MISMATCH')
                    out['end_tick'] = tick; events.append(out)
                    command_rows += out['rows']; command_ticks += out['native_ticks']
                    release_ticks += out['release_ticks']; hold_ticks += out['hold_ticks']
                need(command_rows == q['state_action_transitions'] == report['source_rows']
                     and report['structural_starts'] == entry['structural_starts'], 'CONTENT_ROW_BINDING')
                requested, executed, rejected = bookkeeping(events)
                need((requested, executed, rejected) == (q['requested_decisions'],q['executed_decisions'],q['rejected_decisions']), 'ATTEMPT_DENOMINATOR')
                commands.append({'ordinal': ci, 'phrase': entry['phrase'], 'command': inputs.projected(command_path),
                    'qualification': inputs.projected(q_path), 'producer_physical_status': q['status'],
                    'start_tick': command['start_tick'], 'end_tick': tick, 'events': events,
                    'rows': command_rows, 'native_ticks': command_ticks, 'release_ticks': release_ticks,
                    'hold_ticks': hold_ticks, 'structural_starts': report['structural_starts']})
                rows_total += command_rows
            need(covered == list(range(1,len(by_id)+1)), 'OMITTED_OR_DUPLICATED_EVENT')
            worlds.append({'root': str(root), 'scene': inputs.projected(scene_path),
                           'immutable_event_prefix':inputs.projected(prefix_path),
                           'mutable_journal_read_binding':inputs.projected(journal_path),
                           'journal_scope':'EXACT_STOPPED_COPY_EQUALITY_NOT_FOREVER_IMMUTABLE; later suffix unsupported',
                           'initial_snapshot': inputs.projected(initial_path), 'initial_tick': scene['initial_state']['tick'],
                           'terminal_tick': tick, 'commands': commands})
        need((completed,refused,rows_total) == (151,1,1339)
             and sum(c['producer_physical_status']=='success' for w in worlds for c in w['commands'])==13
             and sum(c['producer_physical_status']=='failed' for w in worlds for c in w['commands'])==3,
             'EXACT007_DENOMINATOR')
        inputs.recheck()
        denied = []
        for provider in prepared.get('file_provider_provenance', []):
            pin_shape(provider['verified_counterpart']); denied.append(provider['verified_counterpart']['path'])
        return {'schema': 'rust-lm-exact007-native-audit-source-plan-v1',
                'preparation': inputs.projected(pp), 'consumer_content': inputs.projected(cp),
                'input_pins': [inputs.projected(p) for p in sorted(inputs.checked)], 'worlds': worlds,
                'expected_runtime': {'package_version': '0.4.0', 'native_sha256': NATIVE_SHA,
                                     'control_source_sha256': controls, 'legacy_helper_sha256': LEGACY_SHA},
                'provider_counterparts_never_executable': denied,
                'counts': {'worlds':4,'attempts':16,'completed_decisions':151,'zero_tick_refusals':1,
                           'source_rows':1339,'historical_supports':support_count},
                'limitations': list(LIMITATIONS), 'real_backend_integration': 'SOURCE_ONLY_UNEXECUTED',
                'native_execution_performed': False, 'qualified_useful_successes':'UNASSESSED_NOT_COMPUTED',
                'admitted':False,'training_ready_starts':0}
    except ContentError: raise
    except (KeyError, TypeError, IndexError, AttributeError, OSError, ValueError, OverflowError, struct.error):
        raise ContentError('MALFORMED_OR_UNSUPPORTED_REPLAY_INPUT') from None


def bookkeeping(events):
    return len(events), sum(e['frames'] is not None for e in events), sum(e['kind']=='rejected_before_motion' for e in events)


def finish_bookkeeping(outcome, events):
    """EXACT frozen finish(): completion FIRST, then refusal bookkeeping ONLY."""
    need(outcome['status'] in ('success','failed','unresolved') and isinstance(outcome['checks'],dict), 'OUTCOME_SCHEMA')
    checks = {}
    for key, value in outcome['checks'].items():
        need(key in CHECK_NAMES and (value is None or type(value) is bool), 'OUTCOME_CHECK_FIELDS')
        checks[key] = value
    status = outcome['status']
    if any(e['kind'] != 'completed' for e in events):
        status = 'failed'; checks['all_decisions_completed'] = False
    requested, executed, rejected = bookkeeping(events)
    return {'status':status,'checks':checks,'requested_decisions':requested,
            'executed_decisions':executed,'rejected_decisions':rejected}


def orchestrate(source_plan, backend, *, allowed_roots):
    """Backend protocol: mocks in this allocation; real backend separately selected."""
    need(source_plan['schema']=='rust-lm-exact007-native-audit-source-plan-v1'
         and source_plan['counts']['completed_decisions']==151 and source_plan['counts']['zero_tick_refusals']==1
         and source_plan['admitted'] is False, 'ORCHESTRATION_SCOPE')
    need(backend.mode in ('mock','native') and len(source_plan['worlds'])==4, 'BACKEND_OR_WORLD_SCOPE')
    need(backend.mode=='mock' or type(backend) is FutureNativeBackend, 'UNTRUSTED_NATIVE_BACKEND_CLAIM')
    for wi, world in enumerate(source_plan['worlds']):
        need(not world.get('continuation_parent'), 'UNSUPPORTED_CONTINUATION_OR_NATIVE')
        need([c['ordinal'] for c in world['commands']]==[1,2,3,4], 'COMMAND_ORDER')
        flat=[e for c in world['commands'] for e in c['events']]
        need(len(flat)==(39,34,40,39)[wi] and [e['decision_id'] for e in flat]==list(range(1,len(flat)+1)),
             'OMITTED_OR_DUPLICATED_EVENT')
        for command in world['commands']:
            for event in command['events']:
                need(event['kind']=='completed' or (event['kind']=='rejected_before_motion' and wi==1
                     and command['ordinal']==4 and event['decision_id']==34), 'UNSUPPORTED_REFUSAL_OR_UNSAFE_EVENT')
    inputs=Inputs(allowed_roots)
    need(bool(source_plan['input_pins']), 'SOURCE_INPUT_POPULATION')
    for item in source_plan['input_pins']: inputs.bind(item)
    reports=[]; completed=refused=controls=steps=restores=0; wi=ci=None
    try:
        # No World/restore/control/step may happen before this returns successfully.
        backend.verify_identity(source_plan['expected_runtime'], source_plan['provider_counterparts_never_executable'])
        for wi, world_plan in enumerate(source_plan['worlds']):
            world=backend.restore_initial(world_plan); restores+=1; previous=None
            for command in world_plan['commands']:
                ci=command['ordinal']; pin_shape(command['qualification'])
                inputs.recheck()
                before=backend.counters(); world, stats=backend.replay_completed(world,world_plan,command)
                after=backend.counters(); completed_events=[e for e in command['events'] if e['kind']=='completed']
                need(stats['observer_readonly'] is True and stats['portable_boundaries_verified'] is True, 'OBSERVER_OR_PORTABLE_MUTATION')
                need(stats['native_ticks']==command['native_ticks']==after['steps']-before['steps']
                     and stats['release_geometry_ticks']==command['release_ticks']
                     and after['controls']-before['controls']==command['rows']
                     and after['restores']-before['restores']==len(completed_events), 'NATIVE_COUNTER_MISMATCH')
                need(stats['constant_hold_ticks']==command['hold_ticks'], 'HOLD_COUNTER_MISMATCH')
                if command['phrase']!='view' and not any(e['kind']!='completed' for e in command['events']):
                    need(stats['constant_hold_ticks']>=2000, 'SUSTAINED_VERIFICATION_MISSING')
                comparisons=[]
                need([x['decision_id'] for x in stats['snapshot_byte_comparisons']]==[e['decision_id'] for e in completed_events], 'SNAPSHOT_COMPARISON_POPULATION')
                for value,event in zip(stats['snapshot_byte_comparisons'],completed_events,strict=True):
                    pin_shape(event['snapshot_after'])
                    pin_shape({'path':'/digest-only.snapshot','bytes':0,'sha256':value['replay_sha256']})
                    need(value['original_sha256']==event['snapshot_after']['sha256']
                         and type(value['bytes_identical']) is bool and isinstance(value['replay_sha256'],str)
                         and len(value['replay_sha256'])==64
                         and value['bytes_identical']==(value['replay_sha256']==value['original_sha256']), 'SNAPSHOT_COMPARISON_BINDING')
                    comparisons.append({key:value[key] for key in ('decision_id','original_sha256','replay_sha256','bytes_identical')})
                for event in command['events']:
                    if event['kind']=='completed': completed+=1; continue
                    need(event['frames'] is None and event['snapshot_after'] is None
                         and backend.tick(world)==event['start_tick']==event['end_tick'], 'REFUSAL_LASTSAFE_BOUNDARY')
                    prior_counters=backend.counters(); token=backend.portable_token(world)
                    backend.check_refusal(world,event)
                    need(backend.counters()==prior_counters and backend.portable_token(world)==token,
                         'REFUSAL_CHANGED_STATE_OR_COUNTERS')
                    refused+=1
                need(backend.tick(world)==command['end_tick'], 'TERMINAL_NATIVE_TICK')
                # Geometry/completion helper outputs stay PRIVATE inside backend/core.
                measured, outcome, expected=backend.measure_and_complete(world,world_plan,command,previous)
                need(measured==expected['measurements'], 'GEOMETRY_REPRODUCTION_MISMATCH')
                result=finish_bookkeeping(outcome,command['events'])
                need(result['status']==expected['status'] and result['checks']==expected['checks']
                     and all(result[k]==expected[k] for k in ('requested_decisions','executed_decisions','rejected_decisions')),
                     'ORIGINAL_RUBRIC_OR_BOOKKEEPING_MISMATCH')
                need(backend.verify_contract(world_plan,command)==command['structural_starts'], 'CONTRACT_REPRODUCTION_MISMATCH')
                reports.append({'world_ordinal':wi,'command_ordinal':command['ordinal'],
                    'producer_physical_status_reproduced':result['status'],'rows':command['rows'],
                    'native_ticks':stats['native_ticks'],'zero_tick_refusals':result['rejected_decisions'],
                    'snapshot_byte_comparisons':comparisons,'qualification':{k:command['qualification'][k] for k in ('path','bytes','sha256')}})
                previous={'phrase':command['phrase'],'status':result['status'],'end_tick':command['end_tick'],
                          'qualification':{k:command['qualification'][k] for k in ('path','bytes','sha256')}}
                controls+=after['controls']-before['controls']; steps+=stats['native_ticks']; restores+=len(completed_events)
        need(completed==151 and refused==1 and len(reports)==16,'ORCHESTRATION_DENOMINATOR')
        inputs.recheck()
        return {'schema':'rust-lm-exact007-native-audit-orchestration-v1','backend_mode':backend.mode,
            'native_execution_performed':backend.mode=='native',
            'counter_scope':'MOCK_COUNTERS_NOT_NATIVE_EVIDENCE' if backend.mode=='mock' else 'QUALIFIED_LEGACY_NATIVE_EVIDENCE',
            'native_rubric_reproduction':'NOT_PERFORMED_MOCK_ONLY' if backend.mode=='mock' else 'REPRODUCED_NOT_USEFUL_QUALIFICATION',
            'restore_scope':'4 initial restores plus151 qualified-helper boundary restores, including4 terminal audit checks; not155 motor actions',
            'counts':{'attempts':16,'completed_decisions':completed,'zero_tick_refusals':refused,
                      'controls':controls,'native_ticks':steps,'original_snapshot_restores':restores},
            'commands':reports,'limitations':list(LIMITATIONS),'qualified_useful_successes':'UNASSESSED_NOT_COMPUTED',
            'admitted':False,'training_ready_starts':0}
    except ContentError as error:
        locator=dict(error.locator)
        if wi is not None: locator['world_ordinal']=wi
        if ci is not None: locator['command_ordinal']=ci
        raise ContentError(error.code,**locator) from None
    except Exception:
        raise ContentError('BACKEND_REPRODUCTION_FAILED',world_ordinal=wi,command_ordinal=ci) from None
    finally: backend.close()


class FutureNativeBackend:
    """OPTIONAL HEAVY path. SOURCE ONLY in current allocation; NEVER mock-tested as native.

    No imports/Worlds in __init__. verify_identity pins the normal installed
    runtime/sibling controls BEFORE restore_initial can call World.restore.
    Existing qualified legacy helpers supply all dynamics/geometry/rubric logic.
    """
    mode='native'
    def __init__(self):
        self.identity_ok=False; self._counts={'steps':0,'controls':0,'restores':0}; self._guard=None

    def verify_identity(self, expected, provider_paths):
        import importlib
        import importlib.metadata
        import importlib.util
        from contextlib import ExitStack
        from unittest.mock import patch
        denied={Path(p).resolve() for p in provider_paths}; sibling=Path(__file__).parent
        need(expected['package_version']=='0.4.0' and expected['native_sha256']==NATIVE_SHA, 'RUNTIME_EXPECTATION')
        need(importlib.metadata.version('legophys')=='0.4.0','INSTALLED_RUNTIME_VERSION')
        for name in CONTROL_NAMES:
            path=(sibling/name).resolve()
            need(path not in denied and digest(path)==expected['control_source_sha256'][name], 'INSTALLED_CONTROL_SOURCE')
            spec_control=importlib.util.find_spec('so101.'+Path(name).stem)
            need(spec_control is not None and spec_control.origin is not None
                 and Path(spec_control.origin).resolve()==path, 'CONTROL_IMPORT_PROVIDER_ORIGIN')
        helper=(sibling/'rust_behavior_validation.py').resolve()
        need(helper not in denied and digest(helper)==expected['legacy_helper_sha256']==LEGACY_SHA,'LEGACY_HELPER_SOURCE')
        helper_spec=importlib.util.find_spec('so101.rust_behavior_validation')
        need(helper_spec is not None and helper_spec.origin is not None
             and Path(helper_spec.origin).resolve()==helper, 'HELPER_IMPORT_PROVIDER_ORIGIN')
        spec=importlib.util.find_spec('legophys'); need(spec is not None and spec.origin is not None,'INSTALLED_PACKAGE_MISSING')
        native_files=list(Path(spec.origin).parent.glob('_native*.so'))
        need(len(native_files)==1 and native_files[0].resolve() not in denied
             and digest(native_files[0])==NATIVE_SHA,'INSTALLED_NATIVE_FILE_IDENTITY')
        # ONLY NOW normal trusted installed heavy modules may be imported.
        legophys=importlib.import_module('legophys'); native=importlib.import_module('legophys._native')
        need(legophys.__version__=='0.4.0' and Path(native.__file__).resolve()==native_files[0].resolve()
             and digest(Path(native.__file__))==NATIVE_SHA,'LOADED_RUNTIME_IDENTITY')
        self.mj=importlib.import_module('mujoco'); self._guard=ExitStack()
        def forbidden(*args,**kwargs): raise ContentError('MUJOCO_DYNAMICS_FORBIDDEN')
        for name in ('mj_step','mj_step1','mj_step2'):
            if hasattr(self.mj,name): self._guard.enter_context(patch.object(self.mj,name,forbidden))
        self.legacy=importlib.import_module('so101.rust_behavior_validation')
        need(Path(self.legacy.__file__).resolve()==helper,'LOADED_HELPER_SOURCE')
        self.World=legophys.World; self.runtime=self.legacy.runtime_identity(); self.identity_ok=True

    def counters(self): return dict(self._counts)
    def tick(self, world): return world.tick
    def portable_token(self, world):
        return hashlib.sha256(canonical(self.legacy.capture_state(world)).encode()).hexdigest()
    def _wrap(self, actual):
        backend=self
        class CountedWorld:
            def __getattr__(self,name): return getattr(actual,name)
            def control(self,target): backend._counts['controls']+=1; return actual.control(target)
            def step(self,ticks):
                need(ticks==1,'EVERY_NATIVE_TICK_REQUIRED'); backend._counts['steps']+=1; return actual.step(1)
        return CountedWorld()
    def _restore(self,pin):
        need(self.identity_ok and digest(Path(pin['path']))==pin['sha256'],'RESTORE_BEFORE_IDENTITY_OR_CHANGED_SNAPSHOT')
        world=self.World.restore(Path(pin['path']).read_bytes()); self._counts['restores']+=1
        return self._wrap(world)
    def restore_initial(self,entry):
        need(self.identity_ok,'RESTORE_BEFORE_IDENTITY_OR_CHANGED_SNAPSHOT')
        scene=load(entry['scene']['path'])
        need(all(scene['physics'][key]==self.runtime[key] for key in ('package_version','native_sha256','machine')),
             'SCENE_RUNTIME_IDENTITY')
        for command in entry['commands']:
            need(load(command['command']['path'])['rubric']==self.legacy.RUBRIC,'FROZEN_RUBRIC_CHANGED')
        world=self._restore(entry['initial_snapshot'])
        need(world.mapping()==scene['mapping'] and self.legacy.capture_state(world)==scene['initial_state'],'INITIAL_PORTABLE_STATE')
        model=self.mj.MjModel.from_xml_path(scene['scene_xml_path'])
        self.observer=self.legacy.ReleaseObserver(model,self.mj.MjData(model),scene['mapping'],scene['target_body_name'])
        return world
    def _rows(self,command):
        return [row for event in command['events'] if event['frames'] for row in records(event['frames']['path'])]
    def replay_completed(self,world,entry,command):
        rows=self._rows(command); scene=load(entry['scene']['path'])
        events={e['decision_id']:load(e['result']['path']) for e in command['events'] if e['frames']}
        decisions={e['decision_id']:load(e['decision']['path']) for e in command['events'] if e['frames']}
        snapshots={e['decision_id']:e['snapshot_after'] for e in command['events'] if e['frames']}
        world,stats=self.legacy.replay_rows(world,self.observer,scene,rows,decisions,events,
            snapshot_loader=lambda e:self._restore(snapshots[e['decision_id']]))
        stats.update(observer_readonly=True,portable_boundaries_verified=True)
        return world,stats
    def check_refusal(self,world,event):
        need(event['kind']=='rejected_before_motion' and self.tick(world)==event['start_tick'],'REFUSAL_LASTSAFE_BOUNDARY')
    def measure_and_complete(self,world,entry,command,previous):
        rows=self._rows(command); scene=load(entry['scene']['path']); frozen=load(command['command']['path']); q=load(command['qualification']['path'])
        measured=self.legacy.geometry_measurements(Path(entry['root']),rows,scene,frozen)
        hold=frozen.get('initial_hold_evidence'); verified=False
        if hold:
            verified=bool(previous and previous['phrase']=='grasp' and previous['status']=='success'
                and previous['end_tick']==command['start_tick'] and hold['path']==previous['qualification']['path']
                and hold['sha256']==previous['qualification']['sha256'] and digest(Path(hold['path']))==hold['sha256'])
            need(verified,'PLACE_HELD_ANCESTRY')
        measured['initial_hold_verified']=verified
        outcome=self.legacy.completion(frozen['command']['phrase'],rows,measured,frozen['destination_world_m'],
            q['checks']['fresh_lm_terminal_image_confirmed'],frozen.get('view_goal'))
        return measured,outcome,q
    def verify_contract(self,entry,command):
        return self.legacy.verify_contract(Path(command['command']['path']).parent,self._rows(command),
            load(command['command']['path']),load(command['qualification']['path']))
    def close(self):
        if self._guard is not None: self._guard.close()


def main():
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--source-plan-only',action='store_true'); mode.add_argument('--execute-native',action='store_true')
    parser.add_argument('--preparation',type=Path,required=True); parser.add_argument('--preparation-sha256',required=True)
    parser.add_argument('--content',type=Path,required=True); parser.add_argument('--content-sha256',required=True)
    parser.add_argument('--allow-input-root',type=Path,action='append',required=True); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); output=args.output.absolute()
    need(not output.exists() and not output.is_symlink() and output.parent.is_dir(), 'OUTPUT_EXISTS_OR_UNSAFE')
    need(not any(output.resolve().is_relative_to(p.resolve()) for p in args.allow_input_root),'OUTPUT_OVERLAPS_INPUTS')
    source=build_source_plan(full_pin(args.preparation,args.preparation_sha256),full_pin(args.content,args.content_sha256),allowed_roots=args.allow_input_root)
    result=source if args.source_plan_only else orchestrate(source,FutureNativeBackend(),allowed_roots=args.allow_input_root)
    # Read inputs again after any separately authorized future backend audit.
    inputs=Inputs(args.allow_input_root)
    for item in source['input_pins']: inputs.bind(item)
    inputs.recheck()
    with output.open('x') as stream: json.dump(result,stream,indent=2,allow_nan=False); stream.write('\n')
    output.chmod(0o644)
    print(json.dumps({'report_sha256':digest(output),'counts':result['counts'],
                      'native_execution_performed':bool(args.execute_native),'admitted':False,'training_ready_starts':0}))


if __name__=='__main__': main()
