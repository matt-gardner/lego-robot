"""One render-only Metal diagnostic of the exact last B4 history requests.

CPU count preflight first. No policy, optimizer, native stepping or render changes.
Launch Metal mode ONLY via persistent sync_gpu_dashboard.py --local launcher.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics as stats
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from so101.cloud_checkpoint import atomic_json
from so101.control_model.scene_update_probe import SceneUpdateProbe, instrument_update
from so101.control_model.live_rust_input import instrumented_renderer, tensor_hash
from so101.control_model.rust_online import OnlineTeacherDataset
from so101.pathtrace_recordings import FrameRenderer, restore_pose, visible_geoms
from so101.robot_sim import BeamSimulation

ROOT=Path(__file__).resolve().parents[1]


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(source):
    log=json.loads(source.read_text())
    assert log['status']=='completed' and len(log['steps'])==6
    identity=log['controlled_identity']
    assert identity['actor_batch']==2 and identity['optimizer_batch']==4 and identity['history']==4
    assert identity['renderer_profile']['samples']==64
    import legophys._native as native
    assert digest(native.__file__)==identity['native_sha256']
    renderer_source=ROOT/'src/so101/pathtrace_recordings.py'
    assert digest(renderer_source)==identity['source_sha256']['src/so101/pathtrace_recordings.py']
    fixture=log['worker_fixtures'][0]
    assert log['worker_fixtures'][1]['xml']==fixture['xml']
    assert digest(fixture['xml'])==fixture['xml_sha256']
    xml=ET.parse(fixture['xml'])
    xml.find('compiler').set('meshdir',fixture['assets'])
    model=mj.MjModel.from_xml_string(ET.tostring(xml.getroot(),encoding='unicode'))
    model.vis.quality.offsamples=0
    names=log['worker_ready'][0]['value']['mapping']['body_names']
    sim=BeamSimulation(model=model,render=False,object_names=tuple(names),distractor_names=())
    # Match the actual parent visual model construction (including its harmless
    # actuator metadata) without creating GL, a policy or any dynamics world.
    geometry={name:hashlib.sha256(getattr(model,name).tobytes()).hexdigest() for name in identity['geometry_sha256']}
    assert geometry==identity['geometry_sha256']
    records=log['steps'][-1]['render_records']
    assert log['steps'][-1]['sample_order']==[[10,0],[10,1],[11,0],[11,1]]
    assert len(records)==16 and sum(not r['reused_in_batch'] for r in records)==10
    requests=[]
    for r in records:
        row=log['episodes'][r['env_id']]['observations'][r['frame_index']]
        assert row['state_id']==r['state_id']
        restore_pose(model,sim.data,row)
        qhash=hashlib.sha256(sim.data.qpos.tobytes()).hexdigest()
        camera=hashlib.sha256(sim.data.cam_xpos.tobytes()+sim.data.cam_xmat.tobytes()).hexdigest()
        assert qhash==r['qpos_sha256'] and camera==r['camera_sha256']
        requests.append(dict(env_id=r['env_id'],frame_index=r['frame_index'],
            reused_in_batch=r['reused_in_batch'],state_id=r['state_id'],qpos_sha256=qhash,
            camera_sha256=camera,row=row))
    return log,sim,requests


def count_preflight(log,sim,requests,source,backend_reference=None):
    model=sim.model
    visible=visible_geoms(model)
    prime=log['episodes'][1]['observations'][12]
    restore_pose(model,sim.data,prime)
    previous={g:np.concatenate((sim.data.geom_xmat[g],sim.data.geom_xpos[g])).copy() for g in visible}
    rows=[]
    for request in requests:
        if request['reused_in_batch']: continue
        restore_pose(model,sim.data,request['row'])
        changed=[g for g in visible if not np.array_equal(previous[g],np.concatenate((sim.data.geom_xmat[g],sim.data.geom_xpos[g])))]
        rows.append(dict(env_id=request['env_id'],frame_index=request['frame_index'],
            visible_geoms=len(visible),changed_geoms=len(changed),
            changed_mesh_geoms=int(sum(model.geom_type[g]==mj.mjtGeom.mjGEOM_MESH for g in changed)),
            unchanged_geoms=len(visible)-len(changed)))
        previous={g:np.concatenate((sim.data.geom_xmat[g],sim.data.geom_xpos[g])).copy() for g in visible}
    assert len(rows)==10
    _,proof=instrument_update(FrameRenderer._update_scene,SceneUpdateProbe(lambda:None))
    mean_update=stats.mean(s['step_seconds'] for s in log['steps'][1:])
    mean_scene=stats.mean(sum(r['scene_update_seconds'] for r in s['render_records']) for s in log['steps'][1:])
    result=dict(kind='CPU scene-update count preflight',status='completed',source=str(source),
        source_sha256=digest(source),geometry_sha256=log['controlled_identity']['geometry_sha256'],
        renderer_profile=log['controlled_identity']['renderer_profile'],
        renderer_source_sha256=digest(ROOT/'src/so101/pathtrace_recordings.py'),
        script_sha256=digest(__file__),probe_sha256=digest(ROOT/'src/so101/control_model/scene_update_probe.py'),
        AST_proof=proof,requests=requests,counts=rows,
        materiality_predeclared=dict(reference_mean_full_B4_update_s=mean_update,
            reference_mean_scene_update_s=mean_scene,
            minimum_static_metadata_cost_s=max(.02*mean_update,.10*mean_scene),
            criterion='Static name/material/prefix metadata must be >=2% complete B4 update AND >=10% scene-update wall before proposing its cache. This is a perfect-elimination upper bound, not an expected gain.'),
        scope='CPU compile/FK/count only; zero Metal renders, native steps, model or optimizer calls.')
    if backend_reference is not None:
        from so101.control_model.backend_update_probe import identities,instrument_backend,BackendUpdateProbe
        from mitsuba.python.util import SceneParameters
        previous=json.loads(backend_reference.read_text())
        assert previous['status']=='completed'
        assert previous['preflight']['requests']==requests
        assert previous['preflight']['renderer_profile']==result['renderer_profile']
        _,backend_proof=instrument_backend(SceneParameters.update,BackendUpdateProbe())
        result['backend']=dict(identities=identities(),AST_proof=backend_proof,
            probe_source_sha256=digest(ROOT/'src/so101/control_model/backend_update_probe.py'),
            previous_render_source=str(backend_reference),previous_render_sha256=digest(backend_reference),
            reference_parameters_update_s=previous['passes'][1]['scene_update_probe']['stages']['mitsuba_parameters_update']['inclusive_s'],
            hypothesis_predeclared='Bottom-up parameters_changed callbacks own >=50% of measured complete parameters.update wall; falsified if callback wall fraction <0.5. Other API buckets remain separately measured, not reclassified as BVH kernels.',
            callback_dominance_threshold_fraction=.5)
    return result


def metal(log,sim,requests,args,preflight):
    import cv2
    import drjit as dr
    profile=dict(log['controlled_identity']['renderer_profile'])
    assert profile['width']==320 and profile['height']==240 and profile['samples']==64
    renderer=instrumented_renderer(sim.model,profile)
    assert renderer.variant==log['controlled_identity']['renderer_variant']=='metal_ad_rgb'
    result=dict(kind='render-only scene-update substage diagnostic',status='starting',steps=[],
        optimizer_updates=0,native_steps=0,preflight=preflight,passes=[],warmups=[],
        source_sha256={str(Path(__file__).resolve().relative_to(ROOT)):digest(__file__),
            'src/so101/control_model/scene_update_probe.py':digest(ROOT/'src/so101/control_model/scene_update_probe.py'),
            'src/so101/pathtrace_recordings.py':digest(ROOT/'src/so101/pathtrace_recordings.py'),
            'src/so101/control_model/live_rust_input.py':digest(ROOT/'src/so101/control_model/live_rust_input.py')})
    if args.backend_detail:
        result['backend_detail']=True
        result['source_sha256']['src/so101/control_model/backend_update_probe.py']=digest(ROOT/'src/so101/control_model/backend_update_probe.py')
    path=args.output/'live_input_training.json'
    atomic_json(path,result)
    started=time.perf_counter()
    prime=log['episodes'][1]['observations'][12]
    def prime_render(label):
        restore_pose(sim.model,sim.data,prime)
        pixels=renderer.render(sim.data,12)
        assert cv2.imwrite(str(args.output/f'{label}.png'),pixels[:,:,::-1])
        result['warmups'].append(dict(file=f'{label}.png',rgb_sha256=hashlib.sha256(pixels.tobytes()).hexdigest()))
    prime_render('startup_scene_build')
    prime_render('startup_material_initialization')
    originals=[]
    for pass_name in ('baseline','instrumented'):
        if pass_name=='instrumented': prime_render('instrumented_prime_same_pose')
        datasets=[]
        for env in range(2):
            rows=[dict(row,action=log['episodes'][env]['transitions'][i]['executed_action'])
                  for i,row in enumerate(log['episodes'][env]['observations'][:-1])]
            # Image-source path only: no target/action is consumed by _image.
            # Use explicit current recorded actions, not a purported teacher.
            dataset=OnlineTeacherDataset(rows,renderer,sim.model,mj.MjData(sim.model),50,
                                          log['normalization'],rows[0]['state'])
            dataset.begin_batch(reuse_history=True)
            datasets.append(dataset)
        probe=SceneUpdateProbe(dr.sync_thread)
        record=dict(name=pass_name,renders=[],requests=[],AST_proof=None)
        original_render=renderer.render
        current={}
        def observed(data,frame):
            start=time.perf_counter()
            pixels=original_render(data,frame)
            wall=time.perf_counter()-start
            key=(current['env_id'],frame)
            assert len(record['renders'])<10
            item=dict(env_id=key[0],frame_index=frame,render_wall_s=wall,
                      timings=dict(renderer.last_timings),rgb_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                      file=f'{pass_name}-env{key[0]}-frame{frame}.png')
            record['renders'].append(item)
            if pass_name=='baseline': originals.append((key,pixels.copy()))
            else:
                expected_key,reference=originals[len(record['renders'])-1]
                assert key==expected_key
                delta=pixels.astype(float)-reference.astype(float)
                item['fresh_pair_comparison']=dict(bitexact=bool(np.array_equal(pixels,reference)),
                    changed_channels=int(np.count_nonzero(delta)),max_abs_uint8=float(np.abs(delta).max()),
                    normalized_mse=float(np.mean((delta/255)**2)))
            # Persist genuine fresh output, outside the measured original render.
            assert cv2.imwrite(str(args.output/item['file']),pixels[:,:,::-1])
            return pixels
        renderer.render=observed
        from contextlib import ExitStack
        backend_probe=None
        try:
            with ExitStack() as stack:
                if pass_name=='instrumented':
                    if args.backend_detail:
                        from so101.control_model.backend_update_probe import BackendUpdateProbe
                        backend_probe=BackendUpdateProbe()
                        record['backend_AST_proof']=stack.enter_context(backend_probe.apply(renderer.scene_parameters))
                    record['AST_proof']=stack.enter_context(probe.apply(renderer))
                for request in requests:
                    current.update(request)
                    dataset=datasets[request['env_id']]
                    before=len(dataset.render_records)
                    image=dataset._image(Path('RECORDED_RUST_STATE_ONLY'),request['row'])
                    value=dataset.render_records[before:]
                    assert len(value)==1 and value[0]['reused_in_batch']==request['reused_in_batch']
                    record['requests'].append(dict(env_id=request['env_id'],frame_index=request['frame_index'],
                        reused_in_batch=value[0]['reused_in_batch'],tensor_sha256=tensor_hash(image)))
                assert len(record['renders'])==10
        finally: renderer.render=original_render
        if pass_name=='instrumented': record['scene_update_probe']=probe.snapshot()
        if backend_probe is not None:record['backend_update_probe']=backend_probe.snapshot()
        result['passes'].append(record)
        atomic_json(path,result)
        print(json.dumps(dict(render_pass=pass_name,fresh_images=len(record['renders']),optimizer_updates=0)),flush=True)
    if args.backend_detail:
        from so101.control_model.backend_update_probe import identities
        pin_start=time.perf_counter()
        result['backend_identities_after']=identities()
        result['backend_post_identity_hash_s']=time.perf_counter()-pin_start
        assert result['backend_identities_after']==preflight['backend']['identities']
    result.update(status='completed',total_seconds=time.perf_counter()-started,
        scope='One render-only job, 20 actual last-B4 fresh renders +3 explicit priming renders;16 history requests/pass with6 original bounded cache hits. No policy/optimizer/native dynamics, no RGB substitution. Added sync is diagnostic, not optimization.')
    atomic_json(path,result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cpu-only',action='store_true')
    p.add_argument('--preflight',type=Path)
    p.add_argument('--backend-detail',action='store_true')
    p.add_argument('--backend-reference',type=Path)
    args=p.parse_args()
    if args.backend_detail != bool(args.backend_reference):raise ValueError('Backend diagnostic needs explicit prior-render reference')
    if not args.output.resolve().is_relative_to(ROOT/'outputs'):raise ValueError('Use own output subdirectory')
    args.output.mkdir(parents=True,exist_ok=False)
    with patch.object(mj,'mj_step',side_effect=AssertionError('MuJoCo dynamics forbidden')):
        log,sim,requests=prepare(args.source)
        try:
            preflight=count_preflight(log,sim,requests,args.source,args.backend_reference)
            atomic_json(args.output/'preflight.json',preflight)
            if args.cpu_only:
                print(json.dumps({k:v for k,v in preflight.items() if k not in ('requests','geometry_sha256')},indent=2))
                return
            if args.preflight is None:raise ValueError('Explicit completed CPU preflight required')
            pinned=json.loads(args.preflight.read_text())
            assert pinned==preflight,'CPU preflight/source/profile/threshold changed'
            metal(log,sim,requests,args,preflight)
        finally:sim.close()


if __name__=='__main__':main()
