"""Immutable inventory002: exact inventory001 prefix + independently checked005.

No old inventory mutation, wrist labels, consumer adapter, training or dynamics.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from so101.teacher_scope_inventory import (CORRECTED,NUMERIC,canonical,digest,load,tape,reference,
    validate_inventory,evidence_identity,grip_predicate,corrected_predicate)

SCHEMA='actual-lm-teacher-scope-inventory-v2'
PARENT_SHA='41f660e62614f9824d860d58ce1c1b6bf70378c8cc30ca61c57c7e1c67b18c27'
NEW='attempt-005-corrected-hold-validation'
FAMILY='69254ee3776b15ac0a6ac08f3d236c2a1b91f6378334700ed0ea24170098b021'
MANIFEST_SHA='0f4d3d88f071bc06b0a62955bbdd6bd5f028429b4f4dd5fcf38ed9a8d026f20e'
FREEZE_SHA='804e77901df4cb9c752eeffe84fffae2ee3445fea4088f790f404fbe3d4d8b3f'
PARENT_VALIDATION_SHA='e4a6f363e89c6de4710999154de333503a26a2634f671bbf4893272caff0c089'


def require_hash(path,expected):
    if digest(path)!=expected:raise ValueError(f'Source hash mismatch: {path}')


def new_role(decision):
    if decision==1:return 'prep'
    if decision in (2,3,4,5,6,8,11,15):return 'approach'
    if decision in (7,9,10,12,13,14,16):return 'closure'
    if decision in (17,18):return 'lift'
    if decision==19:return 'constant_hold'
    raise ValueError('Unreviewed actual005 decision')


def counts(rows,windows):
    unique={(r['family_id'],r['start_tick'],r['end_tick']) for r in rows}
    if len(unique)!=len(rows):raise ValueError('Physical row duplicated; combined source tape is an alias')
    eligible=[r for r in rows if r['scopes'][CORRECTED]['loss_mask']]
    splits=Counter(r['split'] for r in eligible)
    family_count=len({r['family_id'] for r in rows})
    result=dict(unique_rows=len(rows),unique_decisions=len(windows),families=family_count,
        native_ticks=sum(r['native_ticks'] for r in rows),
        native_motor_time_s=float(sum(r['native_ticks'] for r in rows)*.0005),
        roles=dict(sorted(Counter(r['role'] for r in rows).items())),
        corrected_constant_hold_candidate_rows_nonzero=dict(splits),
        corrected_constant_hold={},numeric_grip_retention_loss_candidate_rows=0)
    for split,prefix in [('train','train'),('validation','validation')]:
        part=[r for r in eligible if r['split']==split]
        result['corrected_constant_hold'].update({prefix+'_candidate_rows':len(part),
            prefix+'_candidate_windows':len({r['window_id'] for r in part}),
            prefix+'_candidate_native_ticks':sum(r['native_ticks'] for r in part)})
    return result


def validate_extension(value,parent):
    validate_inventory(parent)
    if value['schema']!=SCHEMA or value['benchmark_only'] is not True or value['admitted'] is not False:
        raise ValueError('Invalid inventory002 identity/admission')
    if value['parent_inventory']['sha256']!=PARENT_SHA:raise ValueError('Wrong parent revision')
    n=len(parent['rows'])
    if canonical(value['rows'][:n])!=canonical(parent['rows']):raise ValueError('Old source rows/masks changed')
    for group in ('sources','windows','original_grades'):
        if set(value[group])!=set(parent[group])|({NEW} if group!='windows' else {f'{NEW}:{i}' for i in range(1,20)}):
            raise ValueError('Source/window population changed')
        for key in parent[group]:
            if canonical(value[group][key])!=canonical(parent[group][key]):raise ValueError(f'Original {group} changed')
    if value['continuous_lineage']!=parent['continuous_lineage']:raise ValueError('Failed-prefix alias/continuation changed')
    source_root=Path(value['source_root']);folder=source_root/NEW
    receipt=source_root.parent/'actual005-parent-validation/validation.json'
    require_hash(receipt,PARENT_VALIDATION_SHA)
    if value['independent_actual005_validation']!=dict(path=str(receipt),sha256=PARENT_VALIDATION_SHA):
        raise ValueError('Independent validation prerequisite changed')
    require_hash(folder/'manifest-teacher-validation-005.json',MANIFEST_SHA)
    require_hash(folder/'family-freeze.json',FREEZE_SHA)
    original_manifest=load(folder/'manifest-teacher-validation-005.json')
    expected_names={'manifest-teacher-validation-005.json','family-freeze.json','scene.json','episode-teacher.json',
        'qualification-teacher.json','full-actual-frames.jsonl','teacher-events.jsonl','initial.snapshot04',
        'terminal-stop.json','initial-side-render-name-collision.json','teacher-observation-audit.json'}
    if set(value['sources'][NEW]['files'])!=expected_names:raise ValueError('New source references incomplete')
    for name in expected_names:
        pin=MANIFEST_SHA if name=='manifest-teacher-validation-005.json' else original_manifest['artifacts'][name]['sha256']
        if value['sources'][NEW]['files'][name]!=reference(source_root,folder/name,pin):
            raise ValueError('New source hash/reference changed')
    actual=tape(folder/'full-actual-frames.jsonl')
    if value['original_grades'][NEW]['original_grade_payload']!=load(folder/'qualification-teacher.json'):
        raise ValueError('Original actual005 grades changed')
    for decision in range(1,20):
        selected=[r for r in actual if r['decision_id']==decision];window=value['windows'][f'{NEW}:{decision}']
        if (window['role']!=new_role(decision) or window['start_index_inclusive']!=selected[0]['index']
                or window['end_index_exclusive']!=selected[-1]['index']+1
                or window['start_tick_exclusive']!=selected[0]['pre']['tick']
                or window['end_tick_inclusive']!=selected[-1]['post']['tick']):
            raise ValueError('Unsafe source window/history bounds')
        if decision!=19 and window['corrected_constant_hold']['passed'] is not False:
            raise ValueError('Other decision window promoted as corrected HOLD')
    hold=[r for r in actual if r['decision_id']==19];prior=actual[hold[0]['index']-1]
    episode=load(folder/'episode-teacher.json')
    radius=next(b['radius_m'] for b in episode['settlement']['bodies'] if b['kind']=='body' and b['id']==1)
    numeric=grip_predicate(hold,prior['diagnostics']['tick_evidence'][-1],radius,episode['grading_rules'])
    observer=load(folder/'decision-019/result.json')['settlement']
    expected=corrected_predicate(hold,prior['action']['joint_targets_rad'],observer,numeric)
    if value['windows'][f'{NEW}:19']['corrected_constant_hold']!=expected or not expected['passed']:
        raise ValueError('New HOLD predicate changed or incomplete')
    if value['windows'][f'{NEW}:19']['actual_native_observer']!=observer:
        raise ValueError('New actual HOLD observer changed')
    if value['windows'][f'{NEW}:19']['numeric_grip_retention']!=numeric:
        raise ValueError('New numeric retention predicate changed')
    added=value['rows'][n:]
    if len(added)!=len(actual) or [r['source_index'] for r in added]!=list(range(len(actual))):
        raise ValueError('New source rows omitted/reordered')
    for r,original in zip(added,actual,strict=True):
        if (r['segment']!=NEW or r['family_id']!=FAMILY or r['split']!='validation'
                or r['decision_id']!=original['decision_id'] or r['role']!=new_role(original['decision_id'])
                or r['start_tick']!=original['pre']['tick'] or r['end_tick']!=original['post']['tick']
                or r['native_ticks']!=original['action']['ticks'] or r['dt_s']!=original['dt_s']
                or r['source_evidence_sha256']!=evidence_identity(original)):
            raise ValueError('New source role/clock/family/evidence changed')
        key=f"{NEW}:{r['decision_id']}"
        window=value['windows'][key]
        if (r['boundary_before'] is not (r['source_index']==window['start_index_inclusive'])
                or r['boundary_after'] is not (r['source_index']==window['end_index_exclusive']-1)):
            raise ValueError('New temporal boundary flag changed')
        if r['window_id']!=key or r['temporal_group']!=key:raise ValueError('Unsafe new temporal group')
        if r['negative_ancestry']!=[] or r['nonmotor_io_ancestry']!=[f'{NEW}:initial-side-render-name-collision']:
            raise ValueError('New source failure/IO ancestry changed')
        should=(r['decision_id']==19)
        if (set(r['scopes'])!={CORRECTED,NUMERIC} or r['scopes'][CORRECTED]['candidate'] is not should
                or r['scopes'][CORRECTED]['loss_mask'] is not should
                or r['scopes'][NUMERIC]['loss_mask'] is not False or r['scopes'][NUMERIC]['candidate'] is not False):
            raise ValueError('Candidate/mask promotion outside final actual005 HOLD')
        if should and not value['windows'][key]['corrected_constant_hold']['passed']:
            raise ValueError('New HOLD candidate lacks complete predicate')
    expected_split=deepcopy(parent['frozen_family_split'])
    expected_split['validation']=sorted(expected_split['validation']+[FAMILY])
    if value['frozen_family_split']!=expected_split:raise ValueError('Frozen family split changed')
    if set(expected_split['train'])&set(expected_split['validation']):raise ValueError('Family leakage')
    if value['counts']!=counts(value['rows'],value['windows']):raise ValueError('Recomputed counts disagree')
    if value['consumer_readiness']['ready'] is not False:raise ValueError('Consumer readiness may not be promoted')
    if value['grade_semantics']['unsupported_lift_force_verified'] or value['grade_semantics']['full_task_success']:
        raise ValueError('Broader success/force promotion')
    return True


def build_extension(parent_path):
    parent_path=Path(parent_path).resolve();require_hash(parent_path,PARENT_SHA)
    parent=load(parent_path);validate_inventory(parent);root=Path(parent['source_root']);folder=root/NEW
    validation_receipt=root.parent/'actual005-parent-validation/validation.json'
    require_hash(validation_receipt,PARENT_VALIDATION_SHA)
    old_wrist=root.parent/'actual-lm-wrist-candidate-v1/revision-002'
    old_wrist_pins={'manifest.json':'bd187ce07d8beba4472215bb03c1b35427d9554cda2d18a20072a1644f3caa79',
        'candidate.json':'f6cbac3dc9b2283bf60d6bec2ef6ffa5047cfddaaa18741f29ace528c6c40c18'}
    for name,pin in old_wrist_pins.items():require_hash(old_wrist/name,pin)
    manifest=load(folder/'manifest-teacher-validation-005.json');require_hash(folder/'manifest-teacher-validation-005.json',MANIFEST_SHA)
    for name,info in manifest['artifacts'].items():require_hash(folder/name,info['sha256'])
    for source in parent['sources'].values():
        for info in source['files'].values():require_hash(root/info['path'],info['sha256'])
    require_hash(folder/'family-freeze.json',FREEZE_SHA)
    freeze=load(folder/'family-freeze.json');episode=load(folder/'episode-teacher.json');scene=load(folder/'scene.json')
    qualification=load(folder/'qualification-teacher.json');actual=tape(folder/'full-actual-frames.jsonl')
    if freeze['family_id']!=FAMILY or freeze['frozen_family_split']!='validation':raise ValueError('Actual005 freeze changed')
    value=deepcopy(parent);value.update(schema=SCHEMA,producer_module_sha256=digest(__file__),
        parent_inventory=dict(path=str(parent_path),sha256=PARENT_SHA),
        parent_producer_module_sha256=parent['producer_module_sha256'],
        parent_temporal_contract=deepcopy(parent['temporal_contract']),
        independent_actual005_validation=dict(path=str(validation_receipt),sha256=PARENT_VALIDATION_SHA))
    names=['manifest-teacher-validation-005.json','family-freeze.json','scene.json','episode-teacher.json',
        'qualification-teacher.json','full-actual-frames.jsonl','teacher-events.jsonl','initial.snapshot04',
        'terminal-stop.json','initial-side-render-name-collision.json','teacher-observation-audit.json']
    value['sources'][NEW]=dict(manifest=reference(root,folder/names[0],MANIFEST_SHA),family_id=FAMILY,split='validation',
        files={name:reference(root,folder/name) for name in names},
        start_tick=actual[0]['pre']['tick'],end_tick=actual[-1]['post']['tick'],transitions=len(actual),
        actual_native_pin=episode['physics'],known_hold_command_defect=False,
        frozen_family_source=reference(root,folder/'family-freeze.json',FREEZE_SHA),
        original_scene=dict(path=scene['scene_xml_path'],sha256=scene['scene_xml_sha256']),
        no_reformula_of_historical_families=True,teacher_actions_stopped=True)
    value['original_grades'][NEW]=dict(source_qualification=reference(root,folder/'qualification-teacher.json'),
        original_grade_payload=qualification,note='Original actual005 grip/lift/full-task grades unchanged; new inventory predicates separate')
    radius=next(b['radius_m'] for b in episode['settlement']['bodies'] if b['kind']=='body' and b['id']==1)
    for decision in sorted({r['decision_id'] for r in actual}):
        selected=[r for r in actual if r['decision_id']==decision];first,last=selected[0]['index'],selected[-1]['index']
        key=f'{NEW}:{decision}';role=new_role(decision)
        intent=folder/f'decision-{decision:03d}/decision.json';result=folder/f'decision-{decision:03d}/result.json'
        before=folder/'initial.snapshot04' if decision==1 else folder/f'decision-{decision-1:03d}/after.snapshot04'
        after=folder/f'decision-{decision:03d}/after.snapshot04'
        prior=actual[first-1]['diagnostics']['tick_evidence'][-1] if first else None
        numeric=grip_predicate(selected,prior,radius,episode['grading_rules'])
        window=dict(role=role,source_decision=reference(root,intent),source_result=reference(root,result),
            skill=load(intent)['skill'],original_observed_frame_id=load(intent)['observed_frame_id'],
            start_index_inclusive=first,end_index_exclusive=last+1,start_tick_exclusive=selected[0]['pre']['tick'],end_tick_inclusive=selected[-1]['post']['tick'],
            before_snapshot=reference(root,before),after_snapshot=reference(root,after),
            before_state_sha256=hashlib.sha256(canonical(selected[0]['pre']).encode()).hexdigest(),
            after_state_sha256=hashlib.sha256(canonical(selected[-1]['post']).encode()).hexdigest(),
            numeric_grip_retention=numeric,command_semantics_defect=False,
            numerical_predicate_rules=episode['grading_rules'],
            corrected_constant_hold=dict(passed=False,reason='Outside final actual005 constant-HOLD window'))
        if decision==19:
            observer=load(result)['settlement'];proof=load(folder/'actual-constant-hold-proof.json')
            if observer!=proof['observer'] or qualification['hold_scope']['physical_pass'] is not True:
                raise ValueError('Original corrected-HOLD evidence disagrees')
            window['actual_native_observer']=observer
            window['actual_constant_hold_proof']=reference(root,folder/'actual-constant-hold-proof.json')
            window['corrected_constant_hold']=corrected_predicate(selected,actual[first-1]['action']['joint_targets_rad'],observer,numeric)
            if not window['corrected_constant_hold']['passed']:raise ValueError('New corrected-HOLD predicate failed')
        value['windows'][key]=window
        for row in selected:
            candidate=decision==19
            value['rows'].append(dict(segment=NEW,source_index=row['index'],source_local_index=row['source_local_index'],
                combined_recovery_index=None,decision_id=decision,window_id=key,temporal_group=key,family_id=FAMILY,split='validation',
                start_tick=row['pre']['tick'],end_tick=row['post']['tick'],start_time_s=row['pre']['time_s'],end_time_s=row['post']['time_s'],
                dt_s=row['dt_s'],native_ticks=row['action']['ticks'],original_phase=row['phase'],role=role,
                negative_ancestry=[],nonmotor_io_ancestry=[f'{NEW}:initial-side-render-name-collision'],
                within_failed_attempt=False,recovery_lineage=False,source_evidence_sha256=evidence_identity(row),
                boundary_before=row['index']==first,boundary_after=row['index']==last,
                scopes={CORRECTED:dict(candidate=candidate,loss_mask=candidate,
                    reason='Complete actual005 constant-target/native-observer/grip window' if candidate else 'Outside final actual005 corrected-HOLD window'),
                    NUMERIC:dict(candidate=False,loss_mask=False,predicate_passed=numeric['passed'],reason='Evidence-only numeric predicate, no loss eligibility assigned')}))
    value['frozen_family_split']['validation']=sorted(parent['frozen_family_split']['validation']+[FAMILY])
    value['counts']=counts(value['rows'],value['windows'])
    value['temporal_contract']=dict(group='one original observed decision; history/targets all eligible within same group',
        candidate_windows={k:dict(source_index_range_half_open=[w['start_index_inclusive'],w['end_index_exclusive']],
            start_tick_exclusive=w['start_tick_exclusive'],end_tick_inclusive=w['end_tick_inclusive'])
            for k,w in value['windows'].items() if w['corrected_constant_hold']['passed']},
        terminal_post_state_is_action_target=False,no_005_lift018_history_or_outside019_targets=True)
    value['consumer_readiness']=dict(ready=False,reasons=['consumer_bridge_pending','Mac_live_sensor_appearance_proof_pending',
        'wrist_derivative_for_inventory002_not_published'],corrected_hold_has_train_and_validation=True)
    value['grade_semantics']['post_transport_settlement_measured']=False
    value['historical_inventory001_and_wrist_candidate002_unchanged']=True
    value['preserved_wrist_candidate002']={name:dict(path=str(old_wrist/name),sha256=pin) for name,pin in old_wrist_pins.items()}
    value['new_wrist_derivative_generated']=False
    value['all_referenced_original_hashes_unchanged']=True
    require_hash(parent_path,PARENT_SHA);require_hash(folder/'manifest-teacher-validation-005.json',MANIFEST_SHA)
    for name,pin in old_wrist_pins.items():require_hash(old_wrist/name,pin)
    validate_extension(value,parent)
    return value


def publish(parent_path,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Immutable inventory002 output already exists')
    value=build_extension(parent_path)
    missing=[];parent=output
    while not parent.exists():missing.append(parent);parent=parent.parent
    output.mkdir(parents=True,exist_ok=False)
    for directory in missing:directory.chmod(0o755)
    path=output/'inventory.json';path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');path.chmod(0o644)
    return path,value


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--parent',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();path,value=publish(args.parent,args.output)
    print(json.dumps(dict(path=str(path),sha256=digest(path),counts=value['counts'],readiness=value['consumer_readiness']),indent=2))


if __name__=='__main__':main()
