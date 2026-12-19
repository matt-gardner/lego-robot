"""Native stock-vs-shared material cold-open to first full-quality RGB. No graph replay or worker isolation.

ABBA: fresh scene for each arm, identical output request; time first, validate after.
Canonical registry/container numbers are diagnostic only. Byte equality is not a Metal requirement.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

import drjit as dr
import mitsuba as mi
import numpy as np
import psutil
import so101.live_dense_photo as core
import so101.control_model.dense_wrist as w


class Shared(w.DenseWristScene):
    scene_local_materials = True


def emit(**k):print(json.dumps(k,sort_keys=True,allow_nan=False),flush=True)
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def sha(x):return hashlib.sha256(x).hexdigest()

def array_hash(x):
    a=np.asarray(x);assert a.dtype.kind in 'bifu'
    return sha(canon([a.dtype.str,a.shape]).encode()+a.tobytes())

def diff(a,b):
    d=abs(a.astype(np.int16)-b.astype(np.int16));return dict(max_code=int(d.max()),different_channels=int(np.count_nonzero(d)),mae=float(d.mean()))

def check_repeat(rep,c):return rep['max_code']<=1 and rep['different_channels']<=23 and c['max_code']<=1 and c['different_channels']<=min(23,max(8,4*rep['different_channels']+4))


def trial(cls,path,f,arm,n,*,geometry_only=False):
    if not geometry_only and (psutil.virtual_memory().available<12*2**30 or psutil.Process().memory_info().rss>52*2**30):raise MemoryError('native headroom guard')
    bind0,mesh0,load0=core._roughplastic,core._mesh,mi.load_dict
    requests=[];loaded={};attached=[];rim={};explicit=inline=0;direct_s=0.
    def bind(spec,pool,*,inline=False):
        requests.append(canon(spec));return bind0(spec,pool,inline=inline)
    def key_for(bs):return canon(bs) if isinstance(bs,dict) else loaded[bs.ptr]
    def load(spec,*args,**kw):
        nonlocal explicit,inline,direct_s
        kind=spec['type']
        if kind=='roughplastic':
            t=time.perf_counter();o=load0(spec,*args,**kw);direct_s+=time.perf_counter()-t;explicit+=1;loaded[o.ptr]=canon(spec);return o
        if kind=='scene':
            it=spec['integrator'];assert (it['type'],it['max_depth'],it['rr_depth'])==('path',12,5)
            if not geometry_only:assert it['samples_per_pass']==256
            for k,x in spec.items():
                if k.startswith('rim'):
                    rim[k]=key_for(x['bsdf']);inline+=int(isinstance(x['bsdf'],dict))
        o=load0(spec,*args,**kw)
        if kind in ('rectangle','cylinder','cube') and 'bsdf' in spec:
            bs=spec['bsdf'];inline+=int(isinstance(bs,dict));attached.append((kind,o,key_for(bs),False))
        return o
    def mesh(name,v,color,p,materials=None):
        cnt=len(requests);m=mesh0(name,v,color,p,materials);assert len(requests)==cnt+1
        expected=canon({'type':'roughplastic','alpha':p['plastic_roughness'],'int_ior':p['plastic_ior'],'diffuse_reflectance':{'type':'rgb','value':np.asarray(color).reshape(-1,3)[0].tolist()}})
        assert requests[-1]==expected and loaded[m.bsdf().ptr]==expected  # actual bound object, not just requested key
        attached.append((name,m,expected,True));return m
    core._roughplastic=bind;core._mesh=mesh;mi.load_dict=load
    try:
        t=time.perf_counter();s=cls.open(path,variant='llvm_ad_rgb' if geometry_only else 'metal_ad_rgb');dr.sync_thread();build=time.perf_counter()-t
        if not geometry_only:
            rgb=s.render_wrist(f);dr.sync_thread();request=time.perf_counter()-t
    finally:core._roughplastic=bind0;core._mesh=mesh0;mi.load_dict=load0
    if not geometry_only:
        assert rgb.dtype==np.uint8 and rgb.shape==(240,320,3)
        emit(stage='request',arm=arm,iteration=n,frame=f,request_to_first_rgb_s=request,scene_open_s=build,first_render_read_s=request-build,
             material_requests=len(requests),distinct_full_specs=len(set(requests)),explicit_roughplastic_load_calls=explicit,
             inline_roughplastic_specs=inline,explicit_roughplastic_load_s=direct_s,rgb_sha=sha(rgb.tobytes()))
    # Now verify actual per-mesh face/vertex/color arrays and bound BSDF properties; not in the cold boundary.
    rim_shapes={shape.id():shape for shape in s._sc.shapes() if shape.id() in rim}
    assert rim_shapes.keys()==rim.keys()
    for key in sorted(rim):attached.append((key,rim_shapes[key],rim[key],False))
    expected_constructions=len(set(requests)) if arm=='B' else len(requests)
    assert len(attached)==len(requests) and explicit+inline==expected_constructions
    table={};actual={};h=hashlib.sha256();mesh_count=0;triangles=0
    for name,obj,key,is_mesh in attached:
        bsdf=obj.bsdf();ptr=bsdf.ptr
        if ptr not in table:
            pars=mi.traverse(bsdf);vals={k:array_hash(pars[k]) for k in sorted(pars.keys())}
            assert vals;table[ptr]=sha(canon(vals).encode())
        if ptr in actual and actual[ptr]!=key:raise ValueError('distinct spec aliased to identical BSDF')
        actual[ptr]=key
        h.update(canon([name,key,table[ptr]]).encode())
        if is_mesh:
            mesh_count+=1;triangles+=int(obj.face_count());h.update(canon([array_hash(obj.vertex_positions_buffer()),array_hash(obj.faces_buffer()),array_hash(obj.attribute_buffer('vertex_color'))]).encode())
    assert len(actual)==expected_constructions
    manifest=h.hexdigest()
    if geometry_only:
        return dict(manifest=manifest,mesh_count=mesh_count,triangles=triangles,requests=len(requests),distinct_specs=len(set(requests)),bound_objects=len(actual),explicit=explicit,inline=inline)
    t=time.perf_counter();rgb2=s.render_wrist(f+1);dr.sync_thread();next_s=time.perf_counter()-t
    masks=[];box0=w.oriented_box_from_mask
    def box(m):masks.append((sha(m.tobytes()),int(m.sum())));return box0(m)
    w.oriented_box_from_mask=box
    try:labels=[s.wrist_labels(i) for i in (f,f+1)]
    finally:w.oriented_box_from_mask=box0
    dr.sync_thread();poses=[(array_hash(s._bodies[i]),array_hash(s._links[i])) for i in (f,f+1)];assert poses[0]!=poses[1]
    emit(stage='binding',arm=arm,iteration=n,realized_bsdfs=len(actual),manifest=manifest,mesh_count=mesh_count,triangles=triangles,
         next_moving_render_s=next_s,mask_witnesses=masks,labels=labels,poses=poses,next_rgb_sha=sha(rgb2.tobytes()))
    return (rgb,rgb2),(manifest,masks,labels,poses)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode',type=Path);p.add_argument('--frame',type=int,required=True);p.add_argument('--order',choices=('ABBA','BAAB'),default='ABBA');a=p.parse_args()
    if platform.system()!='Darwin' or 'metal_ad_rgb' not in mi.variants():raise RuntimeError('native Metal required; no fallback')
    assert mi.__version__=='3.9.1' and dr.__version__=='1.5.0';mi.set_variant('metal_ad_rgb');mi.set_log_level(mi.LogLevel.Error)
    def digest(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    emit(source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=core.PROFILES,text=True).strip(),episode_sha=digest(a.episode/'episode.npz'),
         profile_sha=digest(core.PROFILES/'pile_pathtrace_v1.json'),rig_sha=digest(core.PROFILES/'dense_arm_visual_v1.npz'),
         order=a.order,variant=mi.variant(),spp=1024,pass_spp=256,frame_wh=[320,240],stock_trace=True,process_isolation=False)
    ref=None;images={'A':[],'B':[]}
    for i,arm in enumerate(a.order):
        ims,meta=trial(Shared if arm=='B' else w.DenseWristScene,a.episode,a.frame,arm,i)
        if ref is None:ref=meta
        if meta!=ref:raise ValueError('geometry, vertex colors/material bindings, poses, mask or label changed')
        images[arm].append(ims);gc.collect();dr.sync_thread();dr.flush_malloc_cache()
    ok=True
    for j in (0,1):
        a0,a1=images['A'];rep=diff(a0[j],a1[j]);bs=[diff(a0[j],b[j]) for b in images['B']];passed=all(check_repeat(rep,b) for b in bs)
        ok &= passed;emit(stage='quality',frame=a.frame+j,stock_repeat=rep,candidates=bs,within_repeat=passed)
    emit(complete=True,quality_passed=bool(ok));raise SystemExit(0 if ok else 3)


if __name__=='__main__':main()
