"""Candidate003: two exact inventory002 HOLD windows, producer-only FK/EGL.

No existing revision edits, dynamics/native restore, consumer bridge, Metal,
normalization, optimizer, action collection or admission/readiness promotion.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np

from so101.teacher_scope_inventory import CORRECTED,load,tape,digest
from so101.teacher_scope_inventory_v2 import validate_extension,PARENT_SHA
from so101.teacher_wrist_candidate import (require_hash,strict_camera,verify_assets,verify_identity,
    verify_labels,state_digest,sensor_proof,save_json,ref)
from so101.rust_wrist_labels import calibration,effective_profile,material_mapping,state_labels

SCHEMA='actual-lm-candidate-wrist-fk-v2'
INVENTORY_SHA='bc4fb7f5fdb410299a756b60110eb3b4bc68d54d1983731d30a29c0ded2f7082'
VALIDATION_SHA='ed34cbb5735d404b8ba52b3e89c19926756555cd6da6ae68414001ec63fb5601'
ALLOWED={'attempt-004-rectangular-train:23':'train','attempt-005-corrected-hold-validation:19':'validation'}


def select_windows(inventory,parent):
    validate_extension(inventory,parent)
    selected={}
    for row in inventory['rows']:
        if row['scopes'][CORRECTED]['loss_mask']:
            selected.setdefault(row['window_id'],[]).append(row)
    if set(selected)!=set(ALLOWED):raise ValueError('Only exact004:23TRAIN and005:19VAL windows allowed')
    for key,rows in selected.items():
        window=inventory['windows'][key]
        if any(r['split']!=ALLOWED[key] or r['temporal_group']!=key for r in rows):raise ValueError('Window split/group mismatch')
        if [r['source_index'] for r in rows]!=list(range(window['start_index_inclusive'],window['end_index_exclusive'])):
            raise ValueError('Partial or padded window population')
        if len(rows)!=12:raise ValueError('Unexpected original HOLD interval population')
    return selected


def endpoint_states(selected,source):
    return [source[selected[0]['source_index']]['pre']]+[source[r['source_index']]['post'] for r in selected]


def verify_portable_labels(labels,selected,source,model,episode):
    verify_labels(labels,selected,source,model,episode)
    states=endpoint_states(selected,source)
    for label,state in zip(labels,states,strict=True):
        if label['portable_state']!=state:raise ValueError('Exact portable source state changed')
    return True


def bounded_ordinals(state_count):
    if state_count!=13:raise ValueError('Unexpected complete endpoint population')
    return [0,6,12]


def original_reviews(root,segment,decision):
    reviews=[]
    for number in (decision-1,decision):
        metadata_path=root/segment/f'observation-{number:03d}.json';metadata=load(metadata_path)
        camera=metadata['camera']
        if camera['width']!=640 or camera['height']!=480 or metadata['review_only'] is not True:
            raise ValueError('Original review sensor provenance mismatch')
        image=root/segment/metadata['wrist'];require_hash(image,metadata['wrist_sha256'])
        reviews.append(dict(metadata=ref(metadata_path),frame_id=metadata['frame_id'],tick=metadata['tick'],
            original_actual_640_camera=camera,wrist_rgb=ref(image),raw_depth=ref(root/segment/metadata['depth']),review_only=True))
    return reviews


def preflight(inventory_path):
    """All source/model/camera states validated BEFORE any sensor proof render."""
    import mujoco as mj
    inventory_path=Path(inventory_path).resolve();require_hash(inventory_path,INVENTORY_SHA)
    inventory=load(inventory_path);parent_path=Path(inventory['parent_inventory']['path']);require_hash(parent_path,PARENT_SHA)
    parent=load(parent_path);selected=select_windows(inventory,parent)
    root=Path(inventory['source_root']);validation=root.parent/'scope-inventory002-parent-validation/validation.json'
    require_hash(validation,VALIDATION_SHA)
    old=root.parent/'actual-lm-wrist-candidate-v1/revision-002'
    preserved={str(parent_path):PARENT_SHA,str(inventory_path):INVENTORY_SHA,
        str(old/'manifest.json'):'bd187ce07d8beba4472215bb03c1b35427d9554cda2d18a20072a1644f3caa79',
        str(old/'candidate.json'):'f6cbac3dc9b2283bf60d6bec2ef6ffa5047cfddaaa18741f29ace528c6c40c18'}
    for path,pin in preserved.items():require_hash(Path(path),pin)
    renderer=effective_profile();windows={};runtime={}
    for key,rows in selected.items():
        segment=rows[0]['segment'];decision=rows[0]['decision_id'];entry=inventory['sources'][segment]
        for info in entry['files'].values():require_hash(root/info['path'],info['sha256'])
        episode=load(root/entry['files']['episode-teacher.json']['path']);scene=load(root/entry['files']['scene.json']['path'])
        source=tape(root/entry['files']['full-actual-frames.jsonl']['path'])
        xml=Path(episode['scene']['xml_path']);require_hash(xml,episode['scene']['xml_sha256'])
        assets=episode['scene']['assets'];verify_assets(assets)
        require_hash(Path(scene['source_part_manifest']),scene['source_part_manifest_sha256'])
        tree=ET.parse(xml);meshdir=Path(tree.find('compiler').get('meshdir','.'))
        if not meshdir.is_absolute():meshdir=xml.parent/meshdir
        pinned={Path(a['path']).resolve() for a in assets}
        for element in tree.findall('.//asset/*'):
            filename=element.get('file')
            if filename and (meshdir/filename).resolve() not in pinned:raise ValueError('Unpinned compiled asset dependency')
        model=mj.MjModel.from_xml_path(str(xml));contract=calibration(model)
        strict_camera(contract,{k:v for k,v in scene['camera_contract'].items() if k!='extrinsics_source'})
        target=model.body(episode['task']['target_body_name']).id
        geoms=np.flatnonzero(model.geom_bodyid==target)
        if not len(geoms) or not np.all(model.geom_group[geoms]==2):raise ValueError('Identity-visible source group changed; STOP proof')
        states=endpoint_states(rows,source);data=mj.MjData(model)
        labels=[dict(ordinal=i,source_state_sha256=state_digest(state),portable_state=deepcopy(state),
            view=state_labels(model,data,state,episode,contract)) for i,state in enumerate(states)]
        verify_portable_labels(labels,rows,source,model,episode)
        ordinals=bounded_ordinals(len(states))
        windows[key]=dict(source_segment=segment,decision_id=decision,split=rows[0]['split'],family_id=rows[0]['family_id'],
            source_part_id=scene['source_part_id'],source_episode=ref(root/entry['files']['episode-teacher.json']['path']),
            source_scene=episode['scene'],source_mapping=episode['mapping'],source_task=episode['task'],physical_native_pin=episode['physics'],
            source_catalog=dict(path=scene['source_part_manifest'],sha256=scene['source_part_manifest_sha256']),assets=assets,
            source_original_reviews=original_reviews(root,segment,decision),
            source_intended_training_camera_contract=scene['camera_contract'],
            original_grade_reference=inventory['original_grades'][segment]['source_qualification'],
            original_inventory_window=deepcopy(inventory['windows'][key]),
            source_inspection_audit=ref(root/segment/'teacher-observation-audit.json'),
            camera_contract=contract,camera_pose_provenance='Dynamic wrist FK from exact recorded portable states; original640review extrinsics not substituted',
            material_mapping=material_mapping(model,renderer['effective']),
            body_geom_mapping=[dict(geom_id=i,geom_name=model.geom(i).name,body_id=int(model.geom_bodyid[i]),
                body_name=model.body(int(model.geom_bodyid[i])).name,geom_type=int(model.geom_type[i]),group=int(model.geom_group[i])) for i in range(model.ngeom)],
            labels=labels,transitions=[dict(inventory_row=deepcopy(row),pre_ordinal=i,post_ordinal=i+1) for i,row in enumerate(rows)],
            fixed_sensor_ordinals=ordinals,
            temporal_contract=dict(group=key,all_history_and_targets_must_be_masked_in_same_group=True,
                source_index_range_half_open=[rows[0]['source_index'],rows[-1]['source_index']+1],
                no_preceding_lift_history_or_outside_hold_targets=True,terminal_post_state_is_action_target=False))
        runtime[key]=dict(xml=xml,original=model,episode=episode,states=states)
    return dict(inventory=inventory,parent=parent,selected=selected,windows=windows,runtime=runtime,
        preserved=preserved,renderer=renderer,validation=validation)


def artifact(root,path):return dict(path=str(path.relative_to(root)),sha256=digest(path))


def derive(inventory_path,output):
    import mujoco as mj
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('Immutable candidate003 output already exists')
    prepared=preflight(inventory_path)
    if any(os.environ.get(k)!=v for k,v in {'MUJOCO_GL':'egl','EGL_PLATFORM':'surfaceless','LIBGL_ALWAYS_SOFTWARE':'1'}.items()):
        raise ValueError('Bounded software-EGL proof environment required; no Metal/GPU substitution')
    missing=[];parent=output
    while not parent.exists():missing.append(parent);parent=parent.parent
    output.mkdir(parents=True,exist_ok=False)
    for directory in missing:directory.chmod(0o755)
    # Copy/compile both emitted models and verify identity BEFORE any proof render.
    for key,metadata in prepared['windows'].items():
        runtime=prepared['runtime'][key];folder=output/key.replace(':','-');folder.mkdir(mode=0o755)
        copied=folder/'identity-visible-model.xml';shutil.copyfile(runtime['xml'],copied);copied.chmod(0o644)
        compiled=mj.MjModel.from_xml_path(str(copied))
        identity=verify_identity(runtime['xml'],copied,runtime['original'],compiled)
        metadata.update(candidate_visual_model=artifact(output,copied),identity_visible_proof=identity)
        runtime.update(folder=folder,compiled=compiled)
    # Exactly six proof states; fixed choice never changed after visibility results.
    for key,metadata in prepared['windows'].items():
        runtime=prepared['runtime'][key]
        proof=mj.MjModel.from_xml_path(str(runtime['xml']));original_msaa=int(proof.vis.quality.offsamples)
        proof.vis.quality.offsamples=0
        sensors=[]
        for ordinal in metadata['fixed_sensor_ordinals']:
            sensor=sensor_proof(runtime['folder'],proof,runtime['states'][ordinal],runtime['episode'],metadata['labels'][ordinal],ordinal)
            sensor['files']={name:artifact(output,Path(info['path'])) for name,info in sensor['files'].items()}
            sensors.append(sensor)
        metadata.update(bounded_software_sensor_proofs=sensors,
            proof_render_settings=dict(offscreen_msaa_original=original_msaa,offscreen_msaa_proof_allocation=0,
                override_scope='Separate software-EGL segmentation proof model only; identity models/source XML/materials/futureMetal profile unchanged'))
    windows=prepared['windows'];inventory=prepared['inventory']
    transitions=sum(len(w['transitions']) for w in windows.values());endpoints=sum(len(w['labels']) for w in windows.values())
    for path,pin in prepared['preserved'].items():require_hash(Path(path),pin)
    for key,runtime in prepared['runtime'].items():
        metadata=windows[key];require_hash(runtime['xml'],metadata['source_scene']['xml_sha256']);verify_assets(metadata['assets'])
        verify_portable_labels(metadata['labels'],prepared['selected'][key],
            tape(Path(inventory['source_root'])/metadata['source_segment']/'full-actual-frames.jsonl'),runtime['compiled'],runtime['episode'])
    metadata=dict(schema=SCHEMA,revision=3,producer_module_sha256=digest(__file__),
        helper_source_sha256={name:digest(Path(__file__).with_name(name)) for name in ['teacher_scope_inventory.py','teacher_scope_inventory_v2.py','teacher_wrist_candidate.py','rust_wrist_labels.py','rust_demonstrations.py','pathtrace_pile.py']},
        scope_inventory=ref(Path(inventory_path).resolve()),independent_inventory_parent_validation=ref(prepared['validation']),
        preserved_history=[dict(path=path,sha256=pin) for path,pin in prepared['preserved'].items()],
        original_source_root=inventory['source_root'],original_source_graph=inventory['sources'],
        original_grade_references={k:v['source_qualification'] for k,v in inventory['original_grades'].items()},
        frozen_family_split=inventory['frozen_family_split'],benchmark_only=True,admitted=False,candidate_only=True,
        generated_artifact_path_base='This candidate root; source paths remain explicit original locations',
        windows=windows,population=dict(candidate_transitions=transitions,unique_endpoint_states=endpoints,
            candidate_families=len({w['family_id'] for w in windows.values()}),
            by_split={split:dict(transitions=sum(len(w['transitions']) for w in windows.values() if w['split']==split),
                endpoints=sum(len(w['labels']) for w in windows.values() if w['split']==split)) for split in ['train','validation']},
            software_sensor_proofs=sum(len(w['bounded_software_sensor_proofs']) for w in windows.values())),
        future_live_photoreal_renderer=prepared['renderer'],
        review_contract='Original640x480softwareEGLreviewRGB/depth preserved separately; never resized/retagged as320trainingRGB',
        metal_live_appearance_proof='PENDING for BOTH source models on this exact revision; oldTRAIN-only Mac continuation is NOT proof for newVAL source',
        consumer_readiness=dict(ready=False,reasons=['consumer_bridge_pending','matching_Mac_live_sensor_appearance_proof_for_both_models_pending']),
        original_masks_grades_physics_unchanged=True,source_compiled_identity_checked_per_original_model=True,
        no_crossbuild_native_snapshots=True,new_teacher_actions=0,dynamics_steps=0,native_restore=False,
        normalization_fit=False,optimizer_started=False,bulk_rgb_dataset=False,readiness_promoted=False)
    save_json(output/'candidate.json',metadata)
    manifest=dict(schema=SCHEMA+'-manifest',revision=3,inventory_sha256=INVENTORY_SHA,
        candidate=artifact(output,output/'candidate.json'),benchmark_only=True,admitted=False,ready=False,
        counts=metadata['population'],metal_proof_pending=True,
        artifacts={str(p.relative_to(output)):dict(sha256=digest(p),bytes=p.stat().st_size) for p in sorted(output.rglob('*')) if p.is_file()})
    save_json(output/'manifest.json',manifest)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--inventory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    import mujoco as mj
    def forbidden(*a,**k):raise AssertionError('MuJoCo dynamics forbidden')
    mj.mj_step=forbidden
    print(json.dumps(derive(args.inventory,args.output),indent=2))


if __name__=='__main__':main()
