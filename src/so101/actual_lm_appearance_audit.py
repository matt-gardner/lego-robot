"""Read-only actual-LM candidate audit. Not a training consumer or admission path."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

COMMIT='79a0efb8b68681dc889b7f097994c20721fca0b1'
MANIFEST_SHA='bd187ce07d8beba4472215bb03c1b35427d9554cda2d18a20072a1644f3caa79'
CANDIDATE_SHA='f6cbac3dc9b2283bf60d6bec2ef6ffa5047cfddaaa18741f29ace528c6c40c18'
INVENTORY_SHA='41f660e62614f9824d860d58ce1c1b6bf70378c8cc30ca61c57c7e1c67b18c27'


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def load(path):
    def reject(value):raise ValueError('Nonfinite JSON: '+value)
    return json.loads(Path(path).read_text(),parse_constant=reject)


def local_path(value,data_root,base=None):
    root=Path(data_root).resolve()
    path=Path(value)
    if path.is_absolute():
        marker='/lego-robot-data/'
        if str(path).count(marker)!=1:raise ValueError('Not a declared DATA reference')
        path=root/str(path).split(marker,1)[1]
    else:
        if '..' in path.parts:raise ValueError('Relative reference traversal')
        if base is None:raise ValueError('Relative reference needs explicit source root')
        path=Path(base)/path
    path=path.resolve()
    if not path.is_relative_to(root):raise ValueError('Reference escapes DATA root')
    return path


def verify_reference(info,data_root,base,seen):
    path=local_path(info['path'],data_root,base)
    expected=info['sha256']
    if path in seen:
        if seen[path]!=expected:raise ValueError('Conflicting immutable reference hashes')
    else:
        if digest(path)!=expected:raise ValueError(f'Artifact hash mismatch: {path}')
        seen[path]=expected
    if 'bytes' in info and path.stat().st_size!=info['bytes']:raise ValueError('Artifact size mismatch')
    return path


def walk_references(value,data_root,base,seen):
    if isinstance(value,dict):
        if 'path' in value and 'sha256' in value:verify_reference(value,data_root,base,seen)
        for item in value.values():walk_references(item,data_root,base,seen)
    elif isinstance(value,list):
        for item in value:walk_references(item,data_root,base,seen)


def compiled_fields(model):
    """Independent consumer recomputation of the declared generic field contract."""
    result={}
    for key in dir(model):
        if key.startswith('_'):continue
        value=getattr(model,key)
        if isinstance(value,np.ndarray):
            result[key]=dict(dtype=str(value.dtype),shape=list(value.shape),sha256=hashlib.sha256(value.tobytes()).hexdigest())
        elif type(value) in (str,int,float,bool):result[key]=value
        elif isinstance(value,bytes):result[key]=hashlib.sha256(value).hexdigest()
    return result


def field_differences(expected,actual):
    result=[]
    for key in sorted(expected.keys()|actual.keys()):
        a,b=expected.get(key),actual.get(key)
        if a==b:continue
        ulps=None
        scope='Reference array declares only a digest, not numeric values; do not infer ULPs from hashes.'
        if type(a) is float and type(b) is float and np.isfinite(a) and np.isfinite(b):
            def ordered(v):
                bits=int(np.float64(v).view(np.uint64))
                return (~bits)&((1<<64)-1) if bits>>63 else bits|(1<<63)
            ulps=abs(ordered(a)-ordered(b));scope='Exact ordered IEEE754 float64 scalar ULP distance; not a tolerance.'
        elif not isinstance(a,dict):scope='Non-array/non-float scalar or field population mismatch; no numeric ULP interpretation.'
        result.append(dict(field=key,expected=a,actual=b,exact=False,ULP_difference=ulps,ULP_scope=scope))
    return result


def exact_identity_gate(expected,actual):
    differences=field_differences(expected,actual)
    return dict(passed=not differences,expected_field_count=len(expected),actual_field_count=len(actual),
        differences=differences,exact_equal_count=sum(key in actual and actual[key]==value for key,value in expected.items()),
        policy='Any compiled-field difference blocks dependent camera/Metal proof. No geometry/color/source hash tolerance; explicit camera float equivalence is a later separate check.')


def pinned_source(repo,relative,expected,output):
    data=subprocess.run(['git','show',f'{COMMIT}:{relative}'],cwd=repo,check=True,capture_output=True).stdout
    if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Published producer/helper source hash mismatch: '+relative)
    target=Path(output)/relative
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(data)  # Derived read-only provenance copy, not installed/shared source.
    return target,data


def audit(manifest,data_root,repo,output):
    import mujoco as mj
    import xml.etree.ElementTree as ET
    output=Path(output)
    manifest=Path(manifest).resolve();data_root=Path(data_root).resolve()
    if digest(manifest)!=MANIFEST_SHA:raise ValueError('Exact revision002 manifest required')
    m=load(manifest)
    if m['schema']!='actual-lm-candidate-wrist-fk-v1-manifest' or m['ready'] is not False or m['admitted'] is not False or m['validation_candidate_rows']!=0 or m['train_candidate_rows']!=12:
        raise ValueError('Candidate schema/readiness/population changed')
    seen={manifest:MANIFEST_SHA}
    for name,info in m['artifacts'].items():
        verify_reference(dict(path=str(manifest.parent/name),**info),data_root,manifest.parent,seen)
    candidate_path=verify_reference(m['candidate'],data_root,manifest.parent,seen)
    if digest(candidate_path)!=CANDIDATE_SHA:raise ValueError('Exact candidate hash required')
    c=load(candidate_path)
    inventory_path=verify_reference(c['inventory'],data_root,None,seen)
    if digest(inventory_path)!=INVENTORY_SHA or m['inventory_sha256']!=INVENTORY_SHA:raise ValueError('Inventory pin mismatch')
    inv=load(inventory_path)
    source_root=local_path(inv['source_root'],data_root)
    walk_references(inv,data_root,source_root,seen)
    walk_references(c,data_root,source_root,seen)
    producer_copy=output/'pinned_producer_source'
    scope_path,scope_bytes=pinned_source(repo,'src/so101/teacher_scope_inventory.py',c['helper_source_sha256']['teacher_scope_inventory.py'],producer_copy)
    namespace={'__name__':'pinned_scope_inventory','__file__':str(scope_path)}
    exec(compile(scope_bytes,str(scope_path),'exec'),namespace)
    namespace['validate_inventory'](inv)
    selected=[r for r in inv['rows'] if r['scopes']['corrected_constant_hold']['loss_mask']]
    if [r['source_index'] for r in selected]!=list(range(143,155)) or any(r['decision_id']!=23 or r['split']!='train' or r['role']!='constant_hold' for r in selected):
        raise ValueError('Incorrect masked population')
    if c['original_source_graph']!=inv['sources'] or c['frozen_family_split']!=inv['frozen_family_split']:
        raise ValueError('Source graph/split changed')
    for source in inv['sources'].values():
        original_manifest=verify_reference(source['manifest'],data_root,source_root,seen)
        original=load(original_manifest)
        for name,info in original.get('artifacts',{}).items():
            if isinstance(info,dict) and 'sha256' in info:
                verify_reference(dict(path=str(original_manifest.parent/name),**info),data_root,original_manifest.parent,seen)
    for original in inv['original_grades'].values():
        path=verify_reference(original['source_qualification'],data_root,source_root,seen)
        if load(path)!=original['original_grade_payload']:raise ValueError('Original grade payload changed')
    for i,(row,transition) in enumerate(zip(selected,c['transitions'],strict=True)):
        expected=dict(source_index=row['source_index'],decision_id=row['decision_id'],family_id=row['family_id'],split=row['split'],
            original_interval=[row['start_tick'],row['end_tick']],pre_ordinal=i,post_ordinal=i+1,
            scopes=row['scopes'],negative_ancestry=row['negative_ancestry'],temporal_group=row['temporal_group'])
        if transition!=expected:raise ValueError('Candidate changed masks/temporal boundaries/negative ancestry')
    if c['consumer_readiness']['ready'] is not False or c['normalization_fit'] or c['optimizer_started'] or c['native_restore'] or c['dynamics_steps']!=0:
        raise ValueError('Unsupported readiness/dynamics/training promotion')
    if len(c['labels'])!=13 or c['population']['validation_candidate_transitions']!=0:raise ValueError('Endpoint/VAL population changed')
    for name,h in c['helper_source_sha256'].items():pinned_source(repo,'src/so101/'+name,h,producer_copy)
    pinned_source(repo,'src/so101/teacher_wrist_candidate.py',c['producer_module_sha256'],producer_copy)
    future=c['future_live_photoreal_renderer']
    for relative,h in [('src/so101/pathtrace_recordings.py',future['implementation_sha256']),
            ('src/so101/renderer_profiles/pile_pathtrace_v1.json',future['source_sha256'])]+[
            ('src/so101/'+name,h) for name,h in future['dependency_sha256'].items()]:
        if digest(Path(repo)/relative)!=h:raise ValueError('Local renderer/profile dependency mismatch: '+relative)
    xml=local_path(c['source_scene']['xml_path'],data_root)
    if digest(xml)!=c['source_scene']['xml_sha256']:raise ValueError('Original XML hash mismatch')
    visual=verify_reference(c['candidate_visual_model'],data_root,None,seen)
    if xml.read_bytes()!=visual.read_bytes():raise ValueError('Identity-visible XML is not byte identical')
    tree=ET.fromstring(xml.read_text())
    meshdir=Path(tree.find('compiler').get('meshdir','.'))
    assets={}
    for info in c['assets']:
        path=verify_reference(info,data_root,None,seen)
        name=Path(info['path']).name
        raw=path.read_bytes()
        if name in assets and assets[name]!=raw:raise ValueError('Ambiguous portable VFS asset basename')
        assets[name]=raw
    pinned={str(Path(a['path'])) for a in c['assets']}
    for node in tree.findall('.//asset/*'):
        if node.get('file') and str(meshdir/node.get('file')) not in pinned:raise ValueError('Unpinned compiler file dependency')
    # Exact XML bytes and asset bytes via VFS: no source relocation rewrite or
    # field hash normalization. MuJoCo's VFS resolves the declared file names.
    model=mj.MjModel.from_xml_string(xml.read_text(),assets=assets)
    actual=compiled_fields(model)
    gate=exact_identity_gate(c['identity_visible_proof']['all_compiled_fields'],actual)
    result=dict(kind='actual-LM read-only Mac appearance CPU gate',benchmark_only=True,admitted=False,
        training_ready=False,validation_candidate_rows=0,optimizer_updates=0,native_steps=0,Metal_renders=0,
        manifest_sha256=MANIFEST_SHA,candidate_sha256=CANDIDATE_SHA,inventory_sha256=INVENTORY_SHA,
        trusted_producer_commit=COMMIT,read_only_original_reference_count=len(seen),
        sources_and_original_grades_verified=True,masks_and_temporal_groups_verified=True,
        source_XML_bytes_unchanged=True,portable_compilation='Exact original XML + hash-verified asset-byte VFS; no XML rewrite',
        mujoco_version=mj.__version__,compiled_identity=gate,actual_compiled_fields=actual,
        hypothesis='Exact Mac compiled identity first; only if all declared fields match may fixed0/6/12 sensor/appearance proof proceed. Any mismatch falsifies portability gate and stops dependent proof.',
        fixed_sensor_ordinals=[0,6,12])
    np.savez_compressed(output/'Mac_compiled_arrays.npz',**{name:getattr(model,name) for name in actual if isinstance(getattr(model,name),np.ndarray)})
    if not gate['passed']:
        result.update(status='blocked_compiled_identity',dependent_Metal_proof_started=False,
            blocker='Mac compiled identity differs from immutable declaration; no waiver, geometry change or dependent proof. Numeric Linux array values are not in digest-only declaration, so ULP deltas cannot be invented.')
    else:
        result.update(status='CPU_identity_passed_further_sensor_audit_required',dependent_Metal_proof_started=False)
    # Recheck all hashed originals after audit; do not rewrite their provenance.
    for path,h in seen.items():
        if digest(path)!=h:raise ValueError('Original source changed during audit')
    return result
