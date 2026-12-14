"""Producer-only actual-LM wrist candidate labels and three bounded EGL proofs.

No training adapter, mask promotion, dynamics, native restore, RGB bulk export,
Metal appearance certification, optimizer, normalization or admission.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from so101.teacher_scope_inventory import CORRECTED, canonical, digest, load, tape, validate_inventory
from so101.rust_wrist_labels import (apply_state, calibration, effective_profile, material_mapping,
                                     state_labels, unproject_pixel)

SCHEMA='actual-lm-candidate-wrist-fk-v1'
INVENTORY_SHA='41f660e62614f9824d860d58ce1c1b6bf70378c8cc30ca61c57c7e1c67b18c27'
SEGMENT='attempt-004-rectangular-train'


def require_hash(path, expected):
    if digest(path)!=expected:raise ValueError(f'Source hash mismatch: {Path(path).name}')


def strict_camera(actual, expected):
    """Existing contract: float calibration abs<=1e-12; no type/key coercion."""
    if type(actual) is not type(expected):raise ValueError('Camera type mismatch')
    if type(actual) is dict:
        if actual.keys()!=expected.keys():raise ValueError('Camera keys mismatch')
        for key in actual:strict_camera(actual[key],expected[key])
    elif type(actual) is list:
        if len(actual)!=len(expected):raise ValueError('Camera dimensions mismatch')
        for a,b in zip(actual,expected):strict_camera(a,b)
    elif type(actual) is float:
        if not np.isfinite(actual) or not np.isfinite(expected) or abs(actual-expected)>1e-12:
            raise ValueError('Camera calibration mismatch')
    elif type(actual) not in (int,str) or actual!=expected:
        raise ValueError('Camera exact value mismatch')


def state_digest(state):
    return hashlib.sha256(canonical(state).encode()).hexdigest()


def compiled_fields(model):
    """All public ndarray/scalar/name-buffer fields, including geom/mesh/material/cameras."""
    fields={}
    for key in dir(model):
        if key.startswith('_'):continue
        value=getattr(model,key)
        if isinstance(value,np.ndarray):
            fields[key]=dict(dtype=str(value.dtype),shape=list(value.shape),
                            sha256=hashlib.sha256(value.tobytes()).hexdigest())
        elif type(value) in (str,int,float,bool):fields[key]=value
        elif isinstance(value,bytes):fields[key]=hashlib.sha256(value).hexdigest()
    return fields


def verify_identity(source_xml, candidate_xml, original_model, candidate_model):
    if Path(source_xml).read_bytes()!=Path(candidate_xml).read_bytes():
        raise ValueError('Identity-visible XML must be byte-identical; no group/color/geometry edits')
    original,candidate=compiled_fields(original_model),compiled_fields(candidate_model)
    if original!=candidate:raise ValueError('Compiled physics/appearance identity mismatch')
    return dict(xml_byte_identical=True,compiled_fields_exact=True,compiled_field_count=len(original),
                compiled_fingerprint_sha256=state_digest(original),all_compiled_fields=original,
                visual_group_changes=[],identity_visible=True)


def verify_assets(assets):
    for info in assets:require_hash(Path(info['path']),info['sha256'])


def selected_rows(inventory):
    validate_inventory(inventory)
    rows=[r for r in inventory['rows'] if r['scopes'][CORRECTED]['loss_mask']]
    if (len(rows)!=12 or any(r['segment']!=SEGMENT or r['decision_id']!=23 for r in rows)
            or [r['source_index'] for r in rows]!=list(range(143,155))):
        raise ValueError('Only exact actual004:23 population supported')
    if inventory['consumer_readiness']['ready'] is not False:raise ValueError('Source readiness promotion')
    return rows


def verify_labels(labels, selected, source_rows, model, episode):
    """Recompute every pose/camera/projection; no labels from outside eligible window."""
    import mujoco as mj
    states=[source_rows[selected[0]['source_index']]['pre']]+[
        source_rows[r['source_index']]['post'] for r in selected]
    if len(labels)!=13:raise ValueError('Candidate endpoint population changed')
    data=mj.MjData(model);contract=calibration(model)
    for ordinal,(label,state) in enumerate(zip(labels,states)):
        if label['ordinal']!=ordinal or label['source_state_sha256']!=state_digest(state):
            raise ValueError('Candidate pose/source identity mismatch')
        expected=state_labels(model,data,state,episode,contract)
        strict_camera(label['view']['camera'],expected['camera'])
        for field in ('tick','time_s','target_body_id','target_body_name','target_body_origin_world_m',
                      'target_com_world_m','target_camera_xyz_m','center_uv_normalized','depth_m'):
            if canonical(label['view'][field])!=canonical(expected[field]):
                raise ValueError(f'Candidate state/projection changed: {field}')
    return True


def ref(path):
    return dict(path=str(path),sha256=digest(path))


def save_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');path.chmod(0o644)


def sensor_proof(output,model,state,episode,label,ordinal):
    """Fixed first/middle/last original state, retaining zeros and ray/depth failures."""
    import mujoco as mj
    from PIL import Image
    data=mj.MjData(model);apply_state(model,data,state,episode['mapping'])
    renderer=mj.Renderer(model,height=240,width=320)
    try:
        renderer.update_scene(data,camera='wrist_cam')
        rgb=renderer.render().copy()
        renderer.enable_depth_rendering();depth=renderer.render().copy();renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering();seg=renderer.render().copy();renderer.disable_segmentation_rendering()
    finally:renderer.close()
    target=model.body(episode['task']['target_body_name']).id
    geoms=np.flatnonzero(model.geom_bodyid==target)
    mask=np.isin(seg[:,:,0],geoms)&(seg[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM))
    prefix=f'sensor-{ordinal:02d}'
    paths={}
    for suffix,array in [('rgb.png',rgb),('target-mask.png',(mask*255).astype(np.uint8))]:
        path=output/f'{prefix}-{suffix}';Image.fromarray(array).save(path);path.chmod(0o644);paths[suffix]=ref(path)
    # Raw optical depth/segmentation retained, not clipped/hidden by review visualizations.
    for suffix,array in [('depth.npy',depth),('segmentation.npy',seg)]:
        path=output/f'{prefix}-{suffix}';np.save(path,array);path.chmod(0o644);paths[suffix]=ref(path)
    camera=label['view']['camera'];ys,xs=np.nonzero(mask);rays=[]
    groups=mj.MjvOption().geomgroup
    if len(xs):
        for index in np.unique(np.linspace(0,len(xs)-1,min(16,len(xs)),dtype=int)):
            uv=[float(xs[index])+.5,float(ys[index])+.5]
            origin=unproject_pixel(camera,uv,camera['near_clip_m'])
            direction=unproject_pixel(camera,uv,1.)-np.asarray(camera['position_m'])
            direction/=np.linalg.norm(direction)
            hit=np.array([-1],dtype=np.int32)
            distance=mj.mj_ray(model,data,origin,direction,groups,True,-1,hit)
            ray_depth=float(np.dot(origin+distance*direction-np.asarray(camera['position_m']),camera['forward'])) if distance>=0 else None
            rendered=float(depth[ys[index],xs[index]])
            error=abs(ray_depth-rendered) if ray_depth is not None else None
            rays.append(dict(pixel_center_uv=uv,hit_geom_id=int(hit[0]),hit_geom_name=model.geom(int(hit[0])).name if hit[0]>=0 else None,
                hit_is_target=bool(hit[0] in geoms),distance_from_near_plane_m=float(distance),
                rendered_optical_depth_m=rendered,ray_optical_depth_m=ray_depth,absolute_depth_error_m=error,
                depth_agrees_within_0_1mm=bool(error is not None and np.isfinite(rendered) and error<=.0001)))
    return dict(ordinal=ordinal,source_state_sha256=label['source_state_sha256'],tick=state['tick'],
        renderer='MuJoCo software EGL raster, NOT Metal/Mitsuba photoreal training proof',
        resolution=[320,240],camera=camera,target_pixels=int(mask.sum()),
        target_visibility='zero_or_occluded' if not len(xs) else 'measured_positive_segmentation',
        files=paths,rays=rays,ray_sampling='Up to16 uniformly spaced entries in row-major observed target-mask pixels; fixed state selection independent of visibility',
        all_sampled_rays_target=bool(rays and all(r['hit_is_target'] for r in rays)),
        all_sampled_depths_agree=bool(rays and all(r['depth_agrees_within_0_1mm'] for r in rays)),
        depth_tolerance_m=.0001,calibration_tolerance=1e-12,
        no_state_reselected_on_occlusion_or_failure=True)


def derive(inventory_path,output):
    import mujoco as mj
    inventory_path=Path(inventory_path).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError('Immutable wrist candidate revision already exists')
    require_hash(inventory_path,INVENTORY_SHA)
    inventory=load(inventory_path);selected=selected_rows(inventory)
    root=Path(inventory['source_root'])
    for source in inventory['sources'].values():
        for info in source['files'].values():require_hash(root/info['path'],info['sha256'])
    entry=inventory['sources'][SEGMENT];files=entry['files']
    episode=load(root/files['episode-teacher.json']['path'])
    scene=load(root/files['scene.json']['path'])
    source_rows=tape(root/files['full-actual-frames.jsonl']['path'])
    for r in selected:
        source=source_rows[r['source_index']]
        if source['pre']['tick']!=r['start_tick'] or source['post']['tick']!=r['end_tick']:
            raise ValueError('Inventory/source interval mismatch')
    xml=Path(episode['scene']['xml_path']);require_hash(xml,episode['scene']['xml_sha256'])
    assets=episode['scene']['assets'];verify_assets(assets)
    # Pin all file-backed compiler dependencies; catalog convex vertices are inline XML.
    import xml.etree.ElementTree as ET
    tree=ET.parse(xml);meshdir=Path(tree.find('compiler').get('meshdir','.'))
    if not meshdir.is_absolute():meshdir=xml.parent/meshdir
    pinned={Path(a['path']).resolve() for a in assets}
    for element in tree.findall('.//asset/*'):
        filename=element.get('file')
        if filename and (meshdir/filename).resolve() not in pinned:
            raise ValueError('Unpinned compiled asset dependency')
    original=mj.MjModel.from_xml_path(str(xml))
    target=original.body(episode['task']['target_body_name']).id
    geoms=np.flatnonzero(original.geom_bodyid==target)
    if len(geoms)!=61 or not np.all(original.geom_group[geoms]==2):
        raise ValueError('Expected unchanged already-visible61cell3001 source')
    # Do not touch existing directories or copy/retag any original review RGB.
    missing=[];parent=output
    while not parent.exists():missing.append(parent);parent=parent.parent
    output.mkdir(parents=True,exist_ok=False)
    for directory in missing:directory.chmod(0o755)
    candidate_xml=output/'identity-visible-model.xml';shutil.copyfile(xml,candidate_xml);candidate_xml.chmod(0o644)
    candidate=mj.MjModel.from_xml_path(str(candidate_xml))
    identity=verify_identity(xml,candidate_xml,original,candidate)
    renderer=effective_profile()
    materials=material_mapping(candidate,renderer['effective'])
    contract=calibration(candidate)
    # Declared original intended sensor has provenance separately, not fake static extrinsics.
    declared={k:v for k,v in scene['camera_contract'].items() if k!='extrinsics_source'}
    strict_camera(contract,declared)
    states=[source_rows[selected[0]['source_index']]['pre']]+[source_rows[r['source_index']]['post'] for r in selected]
    data=mj.MjData(candidate)
    labels=[dict(ordinal=i,source_state_sha256=state_digest(state),
                 view=state_labels(candidate,data,state,episode,contract)) for i,state in enumerate(states)]
    verify_labels(labels,selected,source_rows,candidate,episode)
    # Full label population13 states. Transitions refer only to original twelve eligible rows.
    transitions=[dict(source_index=r['source_index'],decision_id=r['decision_id'],family_id=r['family_id'],split=r['split'],
        original_interval=[r['start_tick'],r['end_tick']],pre_ordinal=i,post_ordinal=i+1,
        scopes=r['scopes'],negative_ancestry=r['negative_ancestry'],temporal_group=r['temporal_group']) for i,r in enumerate(selected)]
    # A separate proof renderer gets explicit zero-MSAA allocation for exact segmentation IDs.
    # XML/compiled identity above and future Metal profile are untouched.
    proof_model=mj.MjModel.from_xml_path(str(xml));original_msaa=int(proof_model.vis.quality.offsamples)
    proof_model.vis.quality.offsamples=0
    indices=[0,len(states)//2,len(states)-1]
    sensors=[sensor_proof(output,proof_model,states[i],episode,labels[i],i) for i in indices]
    reviews=[]
    for observation in (22,23):
        review_path=root/SEGMENT/f'observation-{observation:03d}.json'
        review=load(review_path)
        if review['camera']['width']!=640 or review['camera']['height']!=480 or review['review_only'] is not True:
            raise ValueError('Original review sensor provenance changed')
        wrist=root/SEGMENT/review['wrist'];require_hash(wrist,review['wrist_sha256'])
        reviews.append(dict(metadata=ref(review_path),frame_id=review['frame_id'],tick=review['tick'],
            original_actual_640_camera=review['camera'],wrist_rgb=ref(wrist),
            raw_depth=ref(root/SEGMENT/review['depth']),review_only=True))
    metadata=dict(schema=SCHEMA,producer_module_sha256=digest(__file__),
        helper_source_sha256={name:digest(Path(__file__).with_name(name)) for name in ['rust_wrist_labels.py','rust_demonstrations.py','teacher_scope_inventory.py','pathtrace_pile.py']},
        inventory=ref(inventory_path),benchmark_only=True,admitted=False,candidate_only=True,
        scope=CORRECTED,source_segment=SEGMENT,source_episode=ref(root/files['episode-teacher.json']['path']),
        original_source_graph=inventory['sources'],original_grade_references={k:v['source_qualification'] for k,v in inventory['original_grades'].items()},
        original_scope_masks_and_family_split_unchanged=True,frozen_family_split=inventory['frozen_family_split'],
        physical_native_pin=episode['physics'],source_mapping=episode['mapping'],source_task=episode['task'],
        source_scene=episode['scene'],source_catalog=dict(path=scene['source_part_manifest'],sha256=scene['source_part_manifest_sha256']),
        source_original_review=dict(renderer=scene['review_renderer'],resolution=[640,480],review_only=True,
            original_scene_metadata=ref(root/files['scene.json']['path']),
            per_decision_review_provenance=inventory['windows'][f'{SEGMENT}:23']['source_decision'],
            original_observation_endpoints=reviews,
            original_inspection_audit=ref(root/SEGMENT/'teacher-observation-audit.json'),
            originals_not_resized_or_retagged=True),
        source_intended_training_camera_contract=scene['camera_contract'],
        candidate_visual_model=ref(candidate_xml),identity_visible_proof=identity,
        assets=assets,material_mapping=materials,body_geom_mapping=[dict(geom_id=i,geom_name=candidate.geom(i).name,
            body_id=int(candidate.geom_bodyid[i]),body_name=candidate.body(int(candidate.geom_bodyid[i])).name,
            geom_type=int(candidate.geom_type[i]),group=int(candidate.geom_group[i])) for i in range(candidate.ngeom)],
        camera_contract=contract,camera_pose_provenance='Dynamic wrist FK from each exact recorded native state; source review extrinsics are NOT reused',
        labels=labels,transitions=transitions,
        population=dict(candidate_transitions=12,unique_endpoint_states=13,train_candidate_transitions=12,validation_candidate_transitions=0,
            source_index_range_half_open=[143,155],tick_range=[28600,31000],terminal_post_state_is_action_target=False,
            source_checkpoints=inventory['windows'][f'{SEGMENT}:23'],
            no_lift022_history_or_transport024_targets=True),
        bounded_software_sensor_proofs=sensors,
        proof_render_settings=dict(offscreen_msaa_original=original_msaa,offscreen_msaa_proof_allocation=0,
            override_scope='Separate software-EGL proof model only; source XML/physical/material arrays and future Metal profile unchanged'),
        future_live_photoreal_renderer=renderer,metal_live_appearance_proof='PENDING: EGL is NOT Metal/Mitsuba appearance qualification',
        consumer_readiness=dict(ready=False,reasons=['corrected_constant_hold_validation_candidates_zero',
            'standalone_candidate_label_contract_not_consumer_adapter','Metal_live_sensor_appearance_proof_pending','identity_visible_consumer_bridge_pending']),
        original_grades_changed=False,normalization_fit=False,optimizer_started=False,new_collection=False,
        dynamics_steps=0,native_restore=False,bulk_rgb_dataset=False)
    # Catalog and originals must still be the exact source after sensor proof.
    require_hash(Path(scene['source_part_manifest']),scene['source_part_manifest_sha256'])
    require_hash(inventory_path,INVENTORY_SHA);verify_assets(assets);require_hash(xml,episode['scene']['xml_sha256'])
    path=output/'candidate.json';save_json(path,metadata)
    manifest=dict(schema=SCHEMA+'-manifest',inventory_sha256=INVENTORY_SHA,benchmark_only=True,admitted=False,
        candidate=ref(path),artifacts={p.name:dict(sha256=digest(p),bytes=p.stat().st_size) for p in sorted(output.iterdir()) if p.is_file()},
        ready=False,train_candidate_rows=12,validation_candidate_rows=0,metal_proof_pending=True)
    save_json(output/'manifest.json',manifest)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--inventory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    import mujoco as mj
    # Tripwire for all owned helper calls. FK/kinematics/ray queries remain legal.
    def forbidden(*a,**k):raise AssertionError('MuJoCo dynamics forbidden')
    mj.mj_step=forbidden
    print(json.dumps(derive(args.inventory,args.output),indent=2))


if __name__=='__main__':main()
