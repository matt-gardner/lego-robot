"""Scoped candidate002 appearance audit; no training adapter or dynamics."""
from __future__ import annotations
import ast
import builtins
import types
import hashlib
import json
import math
from pathlib import Path
import numpy as np

from so101.actual_lm_appearance_audit import (audit,load,digest,canonical,local_path,compiled_fields,
    MANIFEST_SHA,CANDIDATE_SHA,INVENTORY_SHA)
from so101.actual_lm_portable_identity import compare,typed_equal,DECLARATIONS

PORTABLE_SHA='3a89a944097ea25cd2170c84cd31471efa9fdbde75bce7c0fa070c3c06d0446d'
FIXED=[0,6,12]


def require(value,message):
    if not value:raise ValueError(message)


def selected_helpers(path,names,dependencies=None):
    """Compile unchanged function ASTs from exact hash-pinned producer bytes.

    No collection entrypoint executes. Explicit dependency imports resolve only
    inside this function namespace; sys.modules, packages and builtins are never
    patched. This supports the source's exact box helper as well as mesh cells.
    """
    tree=ast.parse(Path(path).read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    require({n.name for n in nodes}==set(names),'Pinned helper function set changed')
    namespace={'np':np,'math':math,'WIDTH':320,'HEIGHT':240,'__name__':'pinned_FK_audit_only'}
    if dependencies:
        original_import=builtins.__import__
        def scoped_import(name,globals=None,locals=None,fromlist=(),level=0):
            if level==0 and name in dependencies:
                module=dependencies[name]
                require(fromlist and all(hasattr(module,key) for key in fromlist),'Unpinned helper dependency name')
                return module
            return original_import(name,globals,locals,fromlist,level)
        private_builtins=dict(vars(builtins));private_builtins['__import__']=scoped_import
        namespace['__builtins__']=private_builtins
    unit=ast.Module(body=nodes,type_ignores=[])
    ast.fix_missing_locations(unit)
    exec(compile(unit,str(path),'exec'),namespace)
    return namespace,{n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest() for n in nodes}


def differences(expected,actual,path=''):
    if typed_equal(expected,actual):return []
    if type(expected) is dict and type(actual) is dict and expected.keys()==actual.keys():
        return [v for k in expected for v in differences(expected[k],actual[k],path+'.'+k)]
    if type(expected) is list and type(actual) is list and len(expected)==len(actual):
        return [v for i,(a,b) in enumerate(zip(expected,actual)) for v in differences(a,b,f'{path}[{i}]')]
    result=dict(path=path,expected=expected,actual=actual)
    if type(expected) is float and type(actual) is float:
        result['absolute_delta']=abs(expected-actual)
    return [result]


def is_explicit_catalog_cell(kind):
    # Python tuple membership dispatches enum.__eq__(numpy_scalar), unlike
    # scalar==enum. Compare immutable numeric IDs explicitly, never alter arrays.
    return int(kind) in (6,7)


def compile_exact(candidate,data_root):
    import mujoco as mj
    xml=local_path(candidate['source_scene']['xml_path'],data_root)
    require(digest(xml)==candidate['source_scene']['xml_sha256'],'Source XML changed')
    assets={}
    for info in candidate['assets']:
        path=local_path(info['path'],data_root)
        require(digest(path)==info['sha256'],'Source asset changed')
        name=Path(info['path']).name;raw=path.read_bytes()
        require(name not in assets or assets[name]==raw,'VFS ambiguity')
        assets[name]=raw
    return mj.MjModel.from_xml_string(xml.read_text(),assets=assets)


def preflight(manifest,portable,data_root,repo,output):
    import mujoco as mj
    require(digest(manifest)==MANIFEST_SHA and digest(portable)==PORTABLE_SHA,'Immutable manifest/portable proof changed')
    p=load(portable)
    require(p['strict_typed_gate'] is False and p['portable_representation_gate'] is True,'Expected explicit strict-false/portable-true prerequisite')
    for relative,h in p['audit_source_sha256'].items():
        require(digest(Path(portable).parent/'runtime_audit_source'/relative)==h,'Validated portable source archive changed')
    work=Path(output)/'strict_recheck';work.mkdir()
    strict=audit(manifest,data_root,repo,work)
    require(strict['compiled_identity']['passed'] is False,'Original strict mismatch must remain visible')
    cpath=local_path(load(manifest)['candidate']['path'],data_root)
    require(digest(cpath)==CANDIDATE_SHA,'Candidate changed')
    c=load(cpath)
    inv=load(local_path(c['inventory']['path'],data_root))
    model=compile_exact(c,data_root)
    actual=compiled_fields(model)
    require(typed_equal(actual,strict['actual_compiled_fields']),'Current compile cohort changed')
    e=p['exception']
    core=compare(c['identity_visible_proof']['all_compiled_fields'],actual,e['expected_live'],e['actual_live'],
        e['linux_population'],e['mac_population'],DECLARATIONS,DECLARATIONS,p['immutable_source_pins'])
    require(all(typed_equal(v,p[k]) for k,v in core.items()),'Validated portable core changed')
    producer=work/'pinned_producer_source/src/so101'
    cell_helper,cell_AST=selected_helpers(producer/'rust_demonstrations.py',('catalog_cell_vertices',))
    dependency=types.SimpleNamespace(catalog_cell_vertices=cell_helper['catalog_cell_vertices'])
    helpers,helper_AST=selected_helpers(producer/'rust_wrist_labels.py',
        ('calibration','project_world','unproject_pixel','material_mapping','apply_state','state_labels'),
        {'so101.rust_demonstrations':dependency})
    camera_tools,camera_AST=selected_helpers(producer/'teacher_wrist_candidate.py',('strict_camera',))
    h=helpers;strict_camera=camera_tools['strict_camera']
    profile_path=Path(repo)/'src/so101/renderer_profiles/pile_pathtrace_v1.json'
    profile=load(profile_path);profile.update(samples=64,threads=1,width=320,height=240)
    require(typed_equal(profile,c['future_live_photoreal_renderer']['effective']),'Effective profile changed')
    receipt_reference=p['Mac_live_receipt_reference']
    require(digest(receipt_reference['path'])==receipt_reference['sha256'],'Validated Mac live receipt changed')
    receipt=load(receipt_reference['path'])
    for info in receipt['installed_declarations']:require(digest(info['path'])==info['sha256'],'Installed binding declaration changed')
    for path,sha in receipt['binding_binary_sha256'].items():require(digest(path)==sha,'Installed MuJoCo binding binary changed')
    from so101.control_model.backend_update_probe import identities
    backend_pins=identities()
    result=dict(schema='actual-lm-candidate002-Mac-appearance-preflight-v1',status='starting',
        strict_typed_gate=False,portable_representation_gate=True,portable_proof_sha256=PORTABLE_SHA,
        manifest_sha256=MANIFEST_SHA,candidate_sha256=CANDIDATE_SHA,inventory_sha256=INVENTORY_SHA,
        source_contract_unchanged=True,source_reference_count=strict['read_only_original_reference_count'],
        fixed_sensor_ordinals=FIXED,optimizer_updates=0,native_steps=0,Metal_renders=0,
        normalization_fit=False,training_ready=False,admitted=False,
        helper_source_sha256={name:digest(producer/name) for name in ('rust_wrist_labels.py','teacher_wrist_candidate.py','rust_demonstrations.py')},
        selected_helper_AST_sha256={**helper_AST,**camera_AST,**cell_AST},effective_profile=profile,
        future_renderer=c['future_live_photoreal_renderer'],state_checks=[],CPU_ray_checks=[],
        dependency_pins=dict(mitsuba_drjit=backend_pins,mujoco_version=mj.__version__,numpy_version=np.__version__,
            validated_Mac_binding_receipt=receipt_reference,MuJoCo_binary_sha256=receipt['binding_binary_sha256']))
    materials=h['material_mapping'](model,profile)
    result['material_differences']=differences(c['material_mapping'],materials)
    actual_mapping=[dict(geom_id=i,geom_name=model.geom(i).name,body_id=int(model.geom_bodyid[i]),
        body_name=model.body(int(model.geom_bodyid[i])).name,geom_type=int(model.geom_type[i]),group=int(model.geom_group[i])) for i in range(model.ngeom)]
    result['body_geom_mapping_differences']=differences(c['body_geom_mapping'],actual_mapping)
    if result['material_differences'] or result['body_geom_mapping_differences']:
        result.update(status='blocked_material_or_geometry_mapping',preflight_passed=False);return result
    contract=h['calibration'](model)
    strict_camera(contract,c['camera_contract'])
    episode=load(local_path(c['source_episode']['path'],data_root))
    require(typed_equal(episode['mapping'],c['source_mapping']) and typed_equal(episode['task'],c['source_task']),'Episode source mapping/task changed')
    root=local_path(inv['source_root'],data_root)
    tape=local_path(inv['sources'][c['source_segment']]['files']['full-actual-frames.jsonl']['path'],data_root,root)
    rows=[json.loads(line,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('Nonfinite tape'))) for line in tape.read_text().splitlines()]
    states=[rows[143]['pre']]+[rows[i]['post'] for i in range(143,155)]
    data=mj.MjData(model)
    target=model.body(c['source_task']['target_body_name']).id
    target_geoms=set(int(i) for i in np.flatnonzero(model.geom_bodyid==target))
    require(len(target_geoms)==61 and all(model.geom_group[i]==2 and is_explicit_catalog_cell(model.geom_type[i]) for i in target_geoms),'Expected unchanged61explicit source cells group2 identity-visible target')
    diagnostics={'fk_link_max_error','projection_roundtrip_error_m'}
    actual_views=[]
    for ordinal,(state,label) in enumerate(zip(states,c['labels'],strict=True)):
        require(label['ordinal']==ordinal and hashlib.sha256(canonical(state).encode()).hexdigest()==label['source_state_sha256'],'Portable source state identity changed')
        view=h['state_labels'](model,data,state,episode,contract)
        strict_camera(view['camera'],label['view']['camera'])
        cam_diffs=differences(label['view']['camera'],view['camera'])
        expected={k:v for k,v in label['view'].items() if k!='camera' and k not in diagnostics}
        actual_view={k:v for k,v in view.items() if k!='camera' and k not in diagnostics}
        diff=differences(expected,actual_view)
        check=dict(ordinal=ordinal,tick=state['tick'],source_state_sha256=label['source_state_sha256'],
            camera_float_equivalence_passed=True,camera_differences=cam_diffs,
            noncamera_label_differences=diff,
            original_residual_diagnostics={k:label['view'][k] for k in diagnostics},
            actual_residual_diagnostics={k:view[k] for k in diagnostics})
        result['state_checks'].append(check);actual_views.append(view)
        if diff:
            result.update(status='blocked_noncamera_pose_projection_label',preflight_passed=False);return result
    for ordinal in FIXED:
        proof=next(v for v in c['bounded_software_sensor_proofs'] if v['ordinal']==ordinal)
        require(proof['depth_tolerance_m']==.0001 and proof['calibration_tolerance']==1e-12,'Declared sensor tolerances changed')
        h['apply_state'](model,data,states[ordinal],episode['mapping'])
        camera=actual_views[ordinal]['camera']
        for ray in proof['rays']:
            uv=ray['pixel_center_uv']
            origin=h['unproject_pixel'](camera,uv,camera['near_clip_m'])
            direction=h['unproject_pixel'](camera,uv,1.)-np.asarray(camera['position_m']);direction/=np.linalg.norm(direction)
            hit=np.array([-1],dtype=np.int32)
            distance=mj.mj_ray(model,data,origin,direction,mj.MjvOption().geomgroup,True,-1,hit)
            optical=float(np.dot(origin+distance*direction-np.asarray(camera['position_m']),camera['forward'])) if distance>=0 else None
            error=abs(optical-ray['rendered_optical_depth_m']) if optical is not None else None
            check=dict(ordinal=ordinal,pixel_center_uv=uv,hit_geom_id=int(hit[0]),declared_geom_id=ray['hit_geom_id'],
                hit_is_target=bool(hit[0] in target_geoms),optical_depth_m=optical,
                source_raster_optical_depth_m=ray['rendered_optical_depth_m'],absolute_depth_error_m=error)
            result['CPU_ray_checks'].append(check)
            if hit[0]!=ray['hit_geom_id'] or hit[0] not in target_geoms or error is None or error>proof['depth_tolerance_m']:
                result.update(status='blocked_CPU_sensor_ray',preflight_passed=False);return result
    result.update(status='CPU_preflight_passed',preflight_passed=True,
        checks_scope='Exact immutable source/geometry/material/profile/portable model;13FK state/camera/projection checks,48fixed-source pixel CPU rays. Camera float equivalence abs1e-12 only; raster-ray comparison uses original declared0.1mm sensor-depth budget, not geometry tolerance.',
        Metal_prerequisite_only=True,dependent_Metal_started=False)
    return result
