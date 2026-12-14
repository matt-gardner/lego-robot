"""CPU-only original-chain operands for blocked candidate002, not proof continuation."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import platform
import sys
import warnings
from unittest.mock import patch

import mujoco as mj
import numpy as np
from so101.actual_lm_appearance_audit import load,digest,canonical,local_path,compiled_fields,CANDIDATE_SHA,MANIFEST_SHA,field_differences
from so101.actual_lm_live_appearance import selected_helpers,compile_exact,differences
from so101.actual_lm_portable_identity import typed_equal
from so101.cloud_checkpoint import atomic_json

ROOT=Path(__file__).resolve().parents[1]
LINUX_SHA='bfe6890f2103094ce504623c34556fa76453043640ad76b68f31bc5981dbe7ca'


def require(value,message):
    if not value:raise ValueError(message)


def encode(value):
    if isinstance(value,np.ndarray):
        finite=bool(np.isfinite(value).all()) if value.dtype.kind in 'fc' else True
        values=value.tolist() if finite else None
        return dict(dtype=str(value.dtype),dtype_str=value.dtype.str,shape=list(value.shape),strides=list(value.strides),
            values=values,float64_hex=[float(x).hex() for x in value.reshape(-1)],
            raw_sha256=hashlib.sha256(value.tobytes()).hexdigest(),raw_bytes_hex=value.tobytes().hex(),
            all_finite=finite,C_contiguous=bool(value.flags.c_contiguous),F_contiguous=bool(value.flags.f_contiguous),
            data_alignment_mod64=int(value.ctypes.data%64))
    if isinstance(value,dict):return {k:encode(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [encode(v) for v in value]
    if isinstance(value,np.generic):return encode(value.item())
    if type(value) is float and not np.isfinite(value):return {'nonfinite_float_hex':value.hex()}
    return value


def source_helpers(producer):
    import types
    cell,cell_AST=selected_helpers(producer/'rust_demonstrations.py',('catalog_cell_vertices',))
    h,helper_AST=selected_helpers(producer/'rust_wrist_labels.py',
        ('apply_state','calibration','state_labels','project_world','unproject_pixel'),
        {'so101.rust_demonstrations':types.SimpleNamespace(catalog_cell_vertices=cell['catalog_cell_vertices'])})
    return h,cell['catalog_cell_vertices'],{**cell_AST,**helper_AST}


def raw_array_equal(a,b):
    return all(a[k]==b[k] for k in ('dtype','dtype_str','shape','strides','raw_sha256'))


def compare_linux(mac,linux):
    rows=[]
    def compare_array(stage,path,a,b):
        exact=raw_array_equal(a,b)
        rows.append(dict(stage=stage,path=path,raw_dtype_shape_bytes_exact=exact,
            expected_dtype=a['dtype'],actual_dtype=b['dtype'],expected_shape=a['shape'],actual_shape=b['shape'],
            expected_strides=a['strides'],actual_strides=b['strides'],
            expected_raw_sha256=a['raw_sha256'],actual_raw_sha256=b['raw_sha256']))
    rows.append(dict(stage='portable_state',path='portable_state',raw_dtype_shape_bytes_exact=
                     mac['portable_state_canonical_sha256']==linux['portable_state_canonical_sha256']))
    compare_array('qpos','qpos',linux['qpos'],mac['qpos'])
    for key in linux['compiled_camera']:compare_array('compiled_camera',key,linux['compiled_camera'][key],mac['compiled_camera'][key])
    for key in linux['FK_arrays']:compare_array('FK_arrays',key,linux['FK_arrays'][key],mac['FK_arrays'][key])
    order=['center_world','target_com_world','camera_position','right','up','forward','delta',
           'right_element_products','up_element_products','forward_element_products','matmul_xyz','dot_xyz']
    for key in order:compare_array('center_projection',key,linux['center_projection_operands'][key],mac['center_projection_operands'][key])
    for i,(a,b) in enumerate(zip(linux['target_cells'],mac['target_cells'],strict=True)):
        require(a['geom_id']==b['geom_id'] and a['geom_name']==b['geom_name'],'Cell identity changed')
        for key in ('local_vertices','geom_rotation','geom_position','world_vertices'):
            compare_array('target_cells',f'cell{i}.{key}',a[key],b[key])
    for key in linux['bbox_projection_operands']:
        compare_array('bbox_projection',key,linux['bbox_projection_operands'][key],mac['bbox_projection_operands'][key])
    first=next((r for r in rows if not r['raw_dtype_shape_bytes_exact']),None)
    return dict(schema='candidate002-Mac-Linux-first-intermediate-comparison-v1',
        first_differing_intermediate=first,ordered_array_comparisons=rows,
        input_or_FK_difference=any(not r['raw_dtype_shape_bytes_exact'] for r in rows if r['stage'] in
            ('portable_state','qpos','compiled_camera','FK_arrays')),
        scope='Actual captured raw arrays and pinned original arithmetic; no inference from equal residual norms, no tolerance/label correction',
        proof_continuation=False,Metal_renders=0,optimizer_updates=0,native_steps=0)


def collect(args):
    require(digest(args.candidate)==CANDIDATE_SHA and digest(args.linux_receipt)==LINUX_SHA,'Immutable input receipt changed')
    c=load(args.candidate);linux=load(args.linux_receipt)
    blocked=load(args.preflight/'preflight.json')
    require(blocked['status']=='blocked_noncamera_pose_projection_label','Expected blocked original preflight')
    producer=args.preflight/'strict_recheck/pinned_producer_source/src/so101'
    for name in ('rust_wrist_labels.py','rust_demonstrations.py'):
        require(digest(producer/name)==c['helper_source_sha256'][name],'Pinned helper changed')
    require(digest(producer/'teacher_wrist_candidate.py')==c['producer_module_sha256'],'Producer changed')
    h,cell_vertices,AST=source_helpers(producer)
    model=compile_exact(c,args.data_root)
    strict=load(args.preflight/'strict_recheck/audit.json') if (args.preflight/'strict_recheck/audit.json').exists() else None
    # The existing preflight's copied ndarray archive is the exact blocked model;
    # compare all array descriptors rather than assume FK from its residual.
    archive=np.load(args.preflight/'strict_recheck/Mac_compiled_arrays.npz',allow_pickle=False)
    actual=compiled_fields(model)
    for name in archive.files:
        a=archive[name];require(str(a.dtype)==actual[name]['dtype'] and list(a.shape)==actual[name]['shape'] and
            hashlib.sha256(a.tobytes()).hexdigest()==actual[name]['sha256'],'Compiled model changed: '+name)
    episode=load(local_path(c['source_episode']['path'],args.data_root))
    root=local_path(c['original_source_graph'][c['source_segment']]['files']['full-actual-frames.jsonl']['path'],args.data_root,
        local_path(load(local_path(c['inventory']['path'],args.data_root))['source_root'],args.data_root))
    expected_tape=c['original_source_graph'][c['source_segment']]['files']['full-actual-frames.jsonl']['sha256']
    require(digest(root)==expected_tape,'Source tape changed')
    tape=[json.loads(line) for line in root.read_text().splitlines()]
    states=[tape[143]['pre']]+[tape[i]['post'] for i in range(143,155)]
    for i,state in enumerate(states):require(hashlib.sha256(canonical(state).encode()).hexdigest()==c['labels'][i]['source_state_sha256'],'State changed')
    state=states[0];data=mj.MjData(model);warning_records=[];phase={'name':'original-ordinal0'}
    original_show=warnings.showwarning
    def shown(message,category,filename,lineno,file=None,line=None):
        warning_records.append(dict(phase=phase['name'],category=category.__name__,message=str(message),filename=filename,line=lineno))
        original_show(message,category,filename,lineno,file,line)
    FK=['xpos','xipos','xquat','xmat','geom_xpos','geom_xmat','cam_xpos','cam_xmat']
    with warnings.catch_warnings(),patch.object(mj,'mj_step',side_effect=AssertionError('No dynamics')):
        warnings.simplefilter('always');warnings.showwarning=shown
        result=h['state_labels'](model,data,state,episode,h['calibration'](model))
        camera=result['camera'];target=model.body('target_0').id;camid=model.camera('wrist_cam').id
        source_q=data.qpos.copy();qvel=data.qvel.copy();actual_time=float(data.time);FK_arrays={key:getattr(data,key).copy() for key in FK}
        center=data.xpos[target].copy();com=data.xipos[target].copy()
        delta=center-np.asarray(camera['position_m']);right=np.asarray(camera['right']);up=np.asarray(camera['up']);forward=np.asarray(camera['forward'])
        center_products=dict(delta=delta,right=right,up=up,forward=forward,
            right_element_products=delta*right,up_element_products=delta*up,forward_element_products=delta*forward,
            matmul_xyz=np.stack((delta@right,delta@up,-(delta@forward))),
            dot_xyz=np.asarray([np.dot(delta,right),np.dot(delta,up),-np.dot(delta,forward)]),
            center_world=center,target_com_world=com,camera_position=np.asarray(camera['position_m']))
        phase['name']='original-ordinal0-bbox-operands'
        vertices=[];local_cells=[]
        for geom in np.flatnonzero(model.geom_bodyid==target):
            if model.geom_type[geom]==7:
                mesh=int(model.geom_dataid[geom]);start=int(model.mesh_vertadr[mesh]);local=model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
            elif model.geom_type[geom]==6:local=cell_vertices(dict(kind='box',half_extents_m=model.geom_size[geom].tolist()))
            else:raise ValueError('Original primitive changed')
            world=local@data.geom_xmat[geom].reshape(3,3).T+data.geom_xpos[geom]
            local_cells.append(dict(geom_id=int(geom),geom_name=model.geom(int(geom)).name,local_vertices=local,
                geom_rotation=data.geom_xmat[geom].reshape(3,3).copy(),geom_position=data.geom_xpos[geom].copy(),world_vertices=world))
            vertices.extend(world.tolist())
        points=np.array(vertices);relative=points-camera['position_m'];xyz,uv,depth=h['project_world'](camera,vertices)
        lo,hi=uv.min(0),uv.max(0)
        raw_box=[float(lo[0]),float(lo[1]),float(hi[0]),float(hi[1])]
        clipped=[max(0.,raw_box[0]),max(0.,raw_box[1]),min(320.,raw_box[2]),min(240.,raw_box[3])]
        forwarded=mj.MjData(model);forwarded.qpos[:]=source_q;mj.mj_forward(model,forwarded)
        forward_arrays={key:getattr(forwarded,key).copy() for key in FK}
        aggregate=[]
        for ordinal in range(13):
            phase['name']=f'original-ordinal{ordinal}-population'
            view=result if ordinal==0 else h['state_labels'](model,data,states[ordinal],episode,h['calibration'](model))
            ds=differences(c['labels'][ordinal]['view'],view)
            for d in ds:
                if type(d['expected']) is float and type(d['actual']) is float:
                    d['float64_ULP_distance']=field_differences({'value':d['expected']},{'value':d['actual']})[0]['ULP_difference']
            aggregate.append(dict(ordinal=ordinal,tick=states[ordinal]['tick'],exact=not ds,differences=ds,
                all_visible_derived_values_finite=all(view[k] is not None and np.isfinite(np.asarray(view[k],dtype=float)).all() for k in
                    ('target_body_origin_world_m','target_com_world_m','target_camera_xyz_m','center_uv_px'))))
    receipt=dict(schema='candidate002-Mac-ord0-intermediates-v1',scope='CPU numerical diagnosis ONLY; no gate continuation/correction/tolerance change',
        original_candidate_pins={str(args.candidate):CANDIDATE_SHA},ordinal=0,source_index=143,source_tick=state['tick'],
        original_label_recomputed_exactly=typed_equal(result,c['labels'][0]['view']),
        portable_state=state,portable_state_canonical_sha256=hashlib.sha256(canonical(state).encode()).hexdigest(),
        environment=dict(python=sys.version,executable=sys.executable,machine=platform.machine(),numpy=np.__version__,mujoco=mj.__version__,
            numpy_error_policy=np.geterr(),numpy_config=np.show_config(mode='dicts')),
        source_pins=dict(helper=dict(path=str(producer/'rust_wrist_labels.py'),sha256=digest(producer/'rust_wrist_labels.py')),
            xml=c['candidate_visual_model'],assets=c['assets'],binding=dict(path=mj._structs.__file__,sha256=digest(mj._structs.__file__))),
        selected_helper_AST_sha256=AST,qpos=encode(source_q),qvel_FK_buffer=encode(qvel),actual_FK_data_time_s=actual_time,
        compiled_camera=encode(dict(fovy=model.cam_fovy,local_position=model.cam_pos,local_quaternion=model.cam_quat)),
        FK_arrays=encode(FK_arrays),fresh_mj_forward_arrays=encode(forward_arrays),
        helper_vs_fresh_mj_forward_raw_byte_parity={key:FK_arrays[key].tobytes()==forward_arrays[key].tobytes() for key in FK},
        fresh_mj_forward_qpos=encode(forwarded.qpos),
        body_names=[model.body(i).name for i in range(model.nbody)],geom_names=[model.geom(i).name for i in range(model.ngeom)],
        target_id=target,camera_id=camid,camera=camera,center_projection_operands=encode(center_products),target_cells=encode(local_cells),
        bbox_projection_operands=encode(dict(world_vertices=points,camera_position=np.asarray(camera['position_m']),subtracted_world_minus_camera=relative,
            right=right,up=up,forward=forward,xyz=xyz,UV=uv,optical_depth=depth,K=np.asarray(camera['intrinsic_matrix']),min_UV=lo,max_UV=hi)),
        raw_bbox=raw_box,clipped_bbox=clipped,Mac_recomputed_label=encode(result),immutable_declared_label=c['labels'][0]['view'],
        numpy_warnings=warning_records,all13_original_computations=encode(aggregate),
        diagnostic_source_sha256={relative:digest(ROOT/relative) for relative in
            ('scripts/diagnose_actual_lm_numerics.py','src/so101/actual_lm_live_appearance.py')},
        original_projection_errstate='Pinned helper has its original np.errstate(divide=ignore,invalid=ignore) around UV division only; no new suppression. Captured arrays checked separately.',
        renders=0,dynamics_steps=0,tolerance_changed=False,proof_continuation=False)
    atomic_json(args.output/'Mac_ordinal0_receipt.json',receipt)
    comparison=compare_linux(receipt,linux)
    atomic_json(args.output/'first_intermediate_comparison.json',comparison)
    atomic_json(args.output/'all13_derived_field_comparison.json',dict(states=encode(aggregate),
        exact_states=sum(v['exact'] for v in aggregate),all_finite=all(v['all_visible_derived_values_finite'] for v in aggregate),
        gate_changed=False,scope='Once over all13 original states; diagnoses exact/ULP population, not relaxed gate selection'))
    print('Mac operands published; first differing intermediate:',comparison['first_differing_intermediate'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('candidate','preflight','linux-receipt','data-root','output'):p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    require(args.output.resolve()!=ROOT/'outputs' and args.output.resolve().is_relative_to(ROOT/'outputs'),'Use fresh own outputs subdirectory')
    args.output.mkdir(parents=True,exist_ok=False)
    collect(args)
