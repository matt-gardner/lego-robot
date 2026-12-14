"""Immutable inventory of actual-LM row roles and narrow scope candidates.

Not a RustStateCorpus adapter, converted dataset, admission or training launcher.
Original sources/grades remain immutable. No dynamics, rendering or optimizer.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

SCHEMA = 'actual-lm-teacher-scope-inventory-v1'
CORRECTED = 'corrected_constant_hold'
NUMERIC = 'numeric_grip_retention'
ROLES = {'prep', 'approach', 'closure', 'failed_probe', 'recovery', 'lift',
         'constant_hold', 'numeric_retention_defective_hold', 'transport'}
# Frozen source manifests, not a latest-file search or permission to broaden scope.
SOURCES = (
    ('attempt-001', 'manifest-teacher-attempt-001.json', 'be9e3d4856a4b8a3c4d3fff8794b1d5076fb98a856d0c2dfcd550688fcb05a7c', 'episode-teacher.json', 'train'),
    ('attempt-002', 'manifest-teacher-recovery-002.json', '9b751da33ad6d86ac69257560d2e95217c521359ba3c80504f6d0465cc1a0590', 'episode-teacher-combined-v2.json', 'train'),
    ('attempt-003-new-family', 'manifest-teacher-new-family-003.json', 'ca1dc1927513fdafc33510dd2abd97d92a9293f72c6481dd0368f5e2e98059f8', 'episode-teacher.json', 'validation'),
    ('attempt-004-rectangular-train', 'manifest-teacher-rectangular-004.json', '8fa9df079d403fd2cda07832cf29e556ae56c2848a732884a465f44dbb8fff2c', 'episode-teacher.json', 'train'),
)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    def reject(value):raise ValueError(f'Nonfinite JSON: {value}')
    return json.loads(Path(path).read_text(), parse_constant=reject)


def tape(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def reference(root, path, expected=None):
    path = Path(path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Inventory source reference escapes frozen source root')
    actual = digest(path)
    if expected is not None and actual != expected:
        raise ValueError(f'Source hash mismatch: {path.name}')
    return {'path': str(path.relative_to(root)), 'sha256': actual, 'bytes': path.stat().st_size}


def role_for(segment, decision):
    """Explicit reviewed intent ledger, never inferred from a success bit."""
    if segment == 'attempt-001':
        if decision == 1:return 'prep'
        if decision in (2,3,4,5,6,8):return 'approach'
        if decision in (7,9,10,11,12,13,14):return 'closure'
        if decision == 15:return 'failed_probe'
        if decision == 16:return 'recovery'
    elif segment == 'attempt-002':
        if decision in range(1,7):return 'recovery'
        if decision in (7,8):return 'lift'
        if decision == 9:return 'numeric_retention_defective_hold'
    elif segment == 'attempt-003-new-family':
        if decision == 1:return 'prep'
        if decision in (2,3,4,7,9):return 'approach'
        if decision in (5,6,8,10,11,12,13):return 'closure'
        if decision in (14,15):return 'lift'
        if decision == 16:return 'numeric_retention_defective_hold'
    elif segment == 'attempt-004-rectangular-train':
        if decision == 1:return 'prep'
        if decision in (2,3,4,5,6,7,9,12):return 'approach'
        if decision in (8,10,11,13,14,15,16):return 'closure'
        if decision == 17:return 'failed_probe'
        if decision in (18,19,20):return 'recovery'
        if decision in (21,22):return 'lift'
        if decision == 23:return 'constant_hold'
        if decision == 24:return 'transport'
    raise ValueError(f'Unreviewed source decision: {segment}/{decision}')


def evidence_identity(row):
    fields = ('pre','post','action','dt_s','phase','diagnostics')
    return hashlib.sha256(canonical({k:row[k] for k in fields}).encode()).hexdigest()


def grip_predicate(rows, prior, radius, rules):
    """New numerical predicate, not a replacement original grade or force proof."""
    points = [p for row in rows for p in row['diagnostics']['tick_evidence']]
    if not points:return {'passed':False, 'reason':'no_native_tick_evidence'}
    anchor = points[0]['relative_position_m']
    previous = prior
    max_speed = max_slip = 0.
    bilateral = 0
    for p in points:
        values = p['jaw_loads_n']+p['relative_position_m']+p['relative_quaternion_wxyz']
        if len(p['jaw_loads_n']) != 2 or not all(math.isfinite(x) for x in values):
            return {'passed':False, 'reason':'nonfinite_or_invalid_tick_evidence'}
        bilateral += int(all(x > rules['min_jaw_load_n'] for x in p['jaw_loads_n']))
        if previous is None:return {'passed':False, 'reason':'missing_prior_tick'}
        a, b = p['relative_quaternion_wxyz'], previous['relative_quaternion_wxyz']
        dot = abs(sum(x*y for x,y in zip(a,b)))
        denominator = math.sqrt(sum(x*x for x in a)*sum(x*x for x in b))
        if denominator <= 0:return {'passed':False,'reason':'invalid_quaternion'}
        angle = 2*math.acos(min(1., dot/denominator))
        delta = math.dist(p['relative_position_m'],previous['relative_position_m'])
        max_speed = max(max_speed,(delta+radius*angle)/rows[0]['dt_s'])
        max_slip = max(max_slip,math.dist(p['relative_position_m'],anchor))
        previous = p
    return dict(passed=(bilateral==len(points) and max_speed<=rules['max_relative_speed_m_s'] and max_slip<=rules['max_slip_m']),
        native_ticks=len(points),bilateral_estimate_ticks=bilateral,max_relative_speed_m_s=max_speed,
        position_envelope_from_first_tick_m=max_slip,
        scope='Numerical solver-estimated grip retention only; not force/support certification')


def corrected_predicate(rows, prior_command, observer, grip):
    points = [p for row in rows for p in row['diagnostics']['tick_evidence']]
    start,end=rows[0]['pre']['tick'],rows[-1]['post']['tick']
    coverage=[p['tick'] for p in points]==list(range(start+1,end+1))
    constant=(len(prior_command)==6 and all(row['action']['joint_targets_rad']==prior_command for row in rows)
        and all(p.get('native_command_input_rad')==prior_command for p in points))
    settled=(observer.get('settled') is True and observer.get('complete') is True
        and observer.get('end_tick')==end and observer.get('start_tick',-1)>=start
        and observer.get('observed_ticks',0)>=2000 and observer.get('criterion')=='path'
        and observer.get('max_motion_m')==.0001
        and type(observer.get('worst_path_m')) in (int,float)
        and math.isfinite(observer['worst_path_m']) and 0<=observer['worst_path_m']<=.0001)
    return dict(passed=bool(len(points)==2400 and coverage and constant and settled and grip['passed']),
        native_ticks=len(points),native_tick_coverage_exact=coverage,all_six_prior_targets_exact=constant,
        actual_native_observer_settled_at_window_end=settled,grip_retention_passed=grip['passed'],
        start_tick_exclusive=start,end_tick_inclusive=end,
        scope='Actual recorded corrected constant-command HOLD only; no post-transport settlement claim')


def chunk_allowed(rows, start, history, horizon, scope=CORRECTED):
    """Conservative boundary contract: every history/target row must be eligible.

    This is an inventory validator, not a consumer sampler. No padding or crossing
    another decision, failure, segment, split or terminal boundary is authorized.
    """
    if any(type(x) is not int for x in (start,history,horizon)) or history<1 or horizon<1:
        return False
    lo,hi=start-history+1,start+horizon
    if lo<0 or hi>len(rows):return False
    selected=rows[lo:hi]
    if not selected:return False
    group=selected[0]['temporal_group']
    return all(r['temporal_group']==group and r['scopes'][scope]['loss_mask'] is True for r in selected)


def validate_inventory(value):
    if value['schema']!=SCHEMA or value['benchmark_only'] is not True or value['admitted'] is not False:
        raise ValueError('Invalid inventory schema/admission flags')
    seen=set();counts=Counter();candidates=Counter()
    expected_sources={entry[0]:entry for entry in SOURCES}
    for row in value['rows']:
        if row['role'] not in ROLES:raise ValueError('Unknown row role')
        if row['role']!=role_for(row['segment'],row['decision_id']):raise ValueError('Source role changed')
        if row['split']!=expected_sources[row['segment']][4]:raise ValueError('Frozen split changed')
        if row['temporal_group']!=row['window_id'] or row['window_id']!=f"{row['segment']}:{row['decision_id']}":
            raise ValueError('Unsafe temporal group')
        if row['end_tick']-row['start_tick']!=row['native_ticks'] or row['dt_s']!=.0005:
            raise ValueError('Source clock/tick mismatch')
        key=(row['family_id'],row['start_tick'],row['end_tick'])
        if key in seen:raise ValueError('Duplicate physical source interval')
        seen.add(key);counts[row['role']]+=1
        if set(row['scopes'])!={CORRECTED,NUMERIC}:raise ValueError('Unassigned scope')
        if row['segment']=='attempt-002' and row['negative_ancestry']!=['attempt-001:15','attempt-001:rejected-17']:
            raise ValueError('Failed parent ancestry erased')
        if row['segment']=='attempt-004-rectangular-train' and row['decision_id']>=17 and row['negative_ancestry']!=['attempt-004-rectangular-train:17']:
            raise ValueError('Failed004 probe ancestry erased')
        mask=row['scopes'][CORRECTED]['loss_mask']
        numeric=row['scopes'][NUMERIC]['loss_mask']
        if type(mask) is not bool or numeric is not False:raise ValueError('Invalid/unassigned scope mask')
        if row['scopes'][CORRECTED]['candidate'] is not mask:raise ValueError('Candidate/mask disagreement')
        if mask:
            if (row['segment']!='attempt-004-rectangular-train' or row['decision_id']!=23
                    or row['role']!='constant_hold' or row['split']!='train'
                    or not 28600<=row['start_tick']<row['end_tick']<=31000):
                raise ValueError('Corrected-HOLD mask leaked to other source/scope')
            if not value['windows']['attempt-004-rectangular-train:23']['corrected_constant_hold']['passed']:
                raise ValueError('Candidate lacks complete corrected-HOLD evidence')
            candidates[row['split']]+=1
    if len(seen)!=445 or value['counts']['unique_rows']!=445:raise ValueError('Missing source population')
    if dict(counts)!=value['counts']['roles']:raise ValueError('Role counts disagree')
    for segment in expected_sources:
        selected=[r for r in value['rows'] if r['segment']==segment]
        if [r['source_index'] for r in selected]!=list(range(value['sources'][segment]['transitions'])):
            raise ValueError('Source rows omitted/reordered')
        for previous,current in zip(selected,selected[1:]):
            if previous['end_tick']!=current['start_tick']:raise ValueError('Source temporal gap')
    if value['grade_semantics']['numeric_retention_does_not_fill_corrected_validation'] is not True:
        raise ValueError('Historical numeric retention cannot fill corrected validation')
    if dict(candidates)!=value['counts']['corrected_constant_hold_candidate_rows_nonzero']:
        raise ValueError('Mask counts disagree')
    if value['consumer_readiness']['ready'] is not False or candidates['validation']!=0:
        raise ValueError('Corrected-HOLD readiness must fail closed with VAL0')
    if sum(candidates.values())!=12:raise ValueError('Expected only twelve actual004 HOLD intervals')
    return True


def build_inventory(root):
    root=Path(root).resolve()
    sources={};originals={};rows_by_segment={};inventory_rows=[];windows={};pinned={}
    for segment,manifest_name,expected,episode_name,split in SOURCES:
        folder=root/segment
        source_ref=reference(root,folder/manifest_name,expected)
        manifest=load(folder/manifest_name)
        # Verify every hash-pinned original artifact; no need to change its layout.
        for name,info in manifest.get('artifacts',{}).items():
            if isinstance(info,dict) and 'sha256' in info:
                reference(folder,folder/name,info['sha256'])
        episode=load(folder/episode_name);scene=load(folder/'scene.json')
        rows=tape(folder/'full-actual-frames.jsonl');rows_by_segment[segment]=rows
        family=episode['family_id'];assert family==manifest['family_id']
        qualification=load(folder/'qualification-teacher.json')
        files=[folder/manifest_name,folder/episode_name,folder/'scene.json',folder/'qualification-teacher.json',
               folder/'full-actual-frames.jsonl',folder/'teacher-events.jsonl',folder/'initial.snapshot04']
        if segment=='attempt-002':files.append(folder/'combined-parent-recovery-frames.jsonl')
        for path in files:pinned[path]=digest(path)
        sources[segment]=dict(manifest=source_ref,family_id=family,split=split,
            files={path.name:reference(root,path) for path in files},
            start_tick=rows[0]['pre']['tick'],end_tick=rows[-1]['post']['tick'],
            episode_metadata_scope='combined parent105 + recovery64' if segment=='attempt-002' else 'original single collection segment',
            segment_initial_state_sha256=hashlib.sha256(canonical(scene['initial_state']).encode()).hexdigest(),
            transitions=len(rows),actual_native_pin=episode['physics'],
            reset_between_failed_parent_and_recovery=False if segment=='attempt-002' else None,
            known_hold_command_defect=segment in ('attempt-002','attempt-003-new-family'))
        xml_path=Path(scene['scene_xml_path'])
        if digest(xml_path)!=scene['scene_xml_sha256']:raise ValueError('Original scene XML changed')
        target_geoms=ET.parse(xml_path).find(f".//body[@name='{episode['task']['target_body_name']}']").findall('geom')
        sources[segment]['original_scene']=dict(path=str(xml_path),sha256=digest(xml_path),
            target_geom_count=len(target_geoms),target_groups=sorted({g.get('group','0') for g in target_geoms}),
            visible_identity_revision_required=True)
        originals[segment]=dict(source_qualification=reference(root,folder/'qualification-teacher.json'),
            original_grade_payload=qualification,
            note='Original full qualification payload preserved, not regraded/relabelled as this inventory scope')
        radius=next(b['radius_m'] for b in episode['settlement']['bodies'] if b['kind']=='body' and b['id']==episode['task']['target_body_id'])
        rules=episode['grading_rules']
        events=tape(folder/'teacher-events.jsonl')
        ids=sorted({r['decision_id'] for r in rows})
        assert ids==[e['decision_id'] for e in events if e['status']=='completed']
        for decision in ids:
            selected=[r for r in rows if r['decision_id']==decision]
            intent_path=folder/f'decision-{decision:03d}/decision.json'
            intent=load(intent_path)
            result_path=folder/f'decision-{decision:03d}/result.json'
            result=load(result_path)
            before=(folder/'initial.snapshot04' if decision==1 else folder/f'decision-{decision-1:03d}/after.snapshot04')
            after=folder/f'decision-{decision:03d}/after.snapshot04'
            for path in [intent_path,result_path,before,after]:pinned[path]=digest(path)
            role=role_for(segment,decision);key=f'{segment}:{decision}'
            first_index=selected[0]['index'];last_index=selected[-1]['index']
            prev=rows[first_index-1]['diagnostics']['tick_evidence'][-1] if first_index else None
            numeric=grip_predicate(selected,prev,radius,rules)
            window=dict(role=role,source_decision=reference(root,intent_path),source_result=reference(root,result_path),
                skill=intent['skill'],original_observed_frame_id=intent['observed_frame_id'],
                start_index_inclusive=first_index,end_index_exclusive=last_index+1,
                start_tick_exclusive=selected[0]['pre']['tick'],end_tick_inclusive=selected[-1]['post']['tick'],
                before_snapshot=reference(root,before),after_snapshot=reference(root,after),
                before_state_sha256=hashlib.sha256(canonical(selected[0]['pre']).encode()).hexdigest(),
                after_state_sha256=hashlib.sha256(canonical(selected[-1]['post']).encode()).hexdigest(),
                numeric_grip_retention=numeric,
                numerical_predicate_rules=dict(min_jaw_load_estimate_n=rules['min_jaw_load_n'],
                    max_relative_speed_m_s=rules['max_relative_speed_m_s'],max_position_envelope_m=rules['max_slip_m'],
                    target_radius_m=radius,reference='First native tick of this decision; derivative speed also uses preceding actual tick'),
                command_semantics_defect=(role=='numeric_retention_defective_hold'),
                corrected_constant_hold={'passed':False,'reason':'Not the assigned actual004 corrected HOLD window'})
            if segment=='attempt-004-rectangular-train' and decision==23:
                previous_command=rows[first_index-1]['action']['joint_targets_rad']
                observer=result['settlement']
                proof=load(folder/'actual-constant-hold-proof.json')
                assert canonical(observer)==canonical(proof['observer'])
                assert qualification['hold_scope']['physical_pass'] is True
                window['actual_native_observer']=observer
                window['actual_constant_hold_proof']=reference(root,folder/'actual-constant-hold-proof.json')
                window['corrected_constant_hold']=corrected_predicate(selected,previous_command,observer,numeric)
                if not window['corrected_constant_hold']['passed']:raise ValueError('Actual004 candidate predicate failed')
            windows[key]=window
            for row in selected:
                index=row['index']
                assert row['pre']==rows[index-1]['post'] if index else row['pre']==scene['initial_state']
                candidate=window['corrected_constant_hold']['passed']
                ancestry=[]
                if segment=='attempt-001' and decision>=15:ancestry=['attempt-001:15']
                if segment=='attempt-002':ancestry=['attempt-001:15','attempt-001:rejected-17']
                if segment=='attempt-004-rectangular-train' and decision>=17:ancestry=['attempt-004-rectangular-train:17']
                inventory_rows.append(dict(segment=segment,source_index=index,source_local_index=row['source_local_index'],
                    combined_recovery_index=index if segment=='attempt-001' else (105+index if segment=='attempt-002' else None),
                    decision_id=decision,window_id=key,temporal_group=key,family_id=family,split=split,
                    start_tick=row['pre']['tick'],end_tick=row['post']['tick'],
                    start_time_s=row['pre']['time_s'],end_time_s=row['post']['time_s'],dt_s=row['dt_s'],
                    native_ticks=row['action']['ticks'],original_phase=row['phase'],role=role,
                    negative_ancestry=ancestry,within_failed_attempt=segment=='attempt-001',
                    recovery_lineage=segment=='attempt-002' or (segment=='attempt-004-rectangular-train' and decision>=18),
                    source_evidence_sha256=evidence_identity(row),
                    boundary_before=index==first_index,boundary_after=index==last_index,
                    scopes={CORRECTED:dict(candidate=candidate,loss_mask=candidate,
                        reason='Complete actual004 constant-target/native-observer/grip window' if candidate else 'Outside assigned corrected constant-HOLD window'),
                        NUMERIC:dict(candidate=False,loss_mask=False,
                            predicate_passed=numeric['passed'],
                            reason='Separate evidence-only predicate; no numeric-retention loss eligibility assigned')}))
    prefix=rows_by_segment['attempt-001'];recovery=rows_by_segment['attempt-002']
    combined=tape(root/'attempt-002/combined-parent-recovery-frames.jsonl')
    assert prefix[-1]['post']==recovery[0]['pre']
    assert [evidence_identity(r) for r in combined]==[evidence_identity(r) for r in prefix+recovery]
    assert [r['source_segment'] for r in combined]==['attempt-001']*105+['attempt-002']*64
    rejected=load(root/'attempt-001/rejected-decision-017.json')
    assert rejected['native_tick_before']==rejected['native_tick_after']==21000
    unique={(r['family_id'],r['start_tick'],r['end_tick']) for r in inventory_rows}
    assert len(unique)==len(inventory_rows)==445
    train={s['family_id'] for s in sources.values() if s['split']=='train'}
    val={s['family_id'] for s in sources.values() if s['split']=='validation'}
    assert not train&val
    counts=Counter(r['role'] for r in inventory_rows)
    candidates=Counter(r['split'] for r in inventory_rows if r['scopes'][CORRECTED]['loss_mask'])
    value=dict(schema=SCHEMA,source_root=str(root),producer_module_sha256=digest(__file__),
        benchmark_only=True,admitted=False,adapter_for_existing_consumer=False,
        sources=sources,original_grades=originals,windows=windows,rows=inventory_rows,
        frozen_family_split=dict(train=sorted(train),validation=sorted(val)),
        continuous_lineage=dict(parent='attempt-001',child='attempt-002',reset_performed=False,
            continuity_tick=21000,portable_states_exact=True,combined_prefix_physical_evidence_exact=True,
            failed_prefix_rows=105,recovery_only_rows=64,combined_rows=169,
            combined_is_alias_not_extra_training_rows=True,
            rejected_zero_motion_request=reference(root,root/'attempt-001/rejected-decision-017.json')),
        counts=dict(unique_rows=445,unique_decisions=len(windows),families=3,native_ticks=sum(r['native_ticks'] for r in inventory_rows),
            native_motor_time_s=44.5,roles=dict(sorted(counts.items())),
            corrected_constant_hold_candidate_rows_nonzero=dict(candidates),
            corrected_constant_hold=dict(train_candidate_rows=candidates['train'],validation_candidate_rows=candidates['validation'],
                train_candidate_windows=1,validation_candidate_windows=0,train_candidate_native_ticks=2400),
            numeric_grip_retention_loss_candidate_rows=0),
        temporal_contract=dict(group='one original observed decision, never joined across decisions/segments/families',
            action_targets='Original absolute radian targets only; no converted labels in inventory',
            history_and_action_chunks='Every referenced row must be masked eligible in the SAME temporal_group; otherwise reject/pad outside inventory, never borrow another source',
            candidate_group='attempt-004-rectangular-train:23',candidate_source_index_range_half_open=[143,155],
            terminal_post_state_tick=31000,terminal_post_state_is_action_target=False,
            post_transport_observation_must_not_supply_hold_history=True),
        camera_contract=dict(review_only=dict(width=640,height=480,renderer='MuJoCo software-EGL raster RGB/depth',training_rgb=False),
            future_training=dict(camera='wrist_cam',width=320,height=240,
                per_state_fk_derivative_required=True,live_photoreal_sensor_proof_required=True,
                visible_source_identity_path_required=True),
            wrist_rgb_published=False,resizing_or_retagging_review_frames_permitted=False),
        consumer_readiness=dict(ready=False,reasons=['corrected_constant_hold_validation_candidates_zero',
            'standalone_inventory_not_RustStateCorpus_adapter','actual_LM_320_wrist_FK_material_derivative_not_published',
            'identity_visible_consumer_path_and_live_sensor_preflight_pending']),
        grade_semantics=dict(originals_unchanged=True,scope_predicates_are_new_and_separate=True,
            numeric_retention_does_not_fill_corrected_validation=True,counterfactuals_are_teacher_data=False,
            unsupported_lift_force_verified=False,full_task_success=False,post_transport_settlement_measured=False),
        no_collection_no_normalization_no_optimizer=True,
        all_referenced_original_hashes_unchanged=all(digest(path)==expected for path,expected in pinned.items()))
    validate_inventory(value)
    return value


def publish(root, output):
    output=Path(output)
    if output.exists():raise FileExistsError('Immutable inventory revision already exists')
    value=build_inventory(root)
    output.mkdir(parents=True,exist_ok=False)
    path=output/'inventory.json';path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');path.chmod(0o644)
    return path,value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();path,value=publish(args.source_root,args.output)
    print(json.dumps(dict(path=str(path),sha256=digest(path),counts=value['counts'],readiness=value['consumer_readiness']),indent=2))


if __name__=='__main__':main()
