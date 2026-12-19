"""Focused stale-TLAS/scene-return RGB fidelity check; not a warm speed benchmark.

Candidate V/P scenes stay live across V→P→V. Stock reference arms use a single
scene at a time: emitter, camera, mesh, material, film and seed are identical;
stock reference clocks are not compared to dual-resident candidate wall time.
"""
import argparse
import gc
import json
from pathlib import Path
import platform
import subprocess
import time

import drjit as dr
import mitsuba as mi
import numpy as np
import so101.control_model.dense_wrist as w
from so101.experimental_wrist_replay import ReplayWristScene
from so101.live_dense_photo import PROFILES
from test_wrist_graph_metal import emit,guard,open_scene,release,sha,image_diff,near_repeat


# id, scene, frame, seed, alternate target pose? All states are unchanged real
# records except one explicit control (PLACE target from f358 at f490 wrist).
REQ=dict(view=('V',64,1172,False),place=('P',490,1598,False),moved=('P',490,1598,True),next_view=('V',65,1173,False))
SEQUENCE=[('view','view'),('place','place'),('moved','moved'),('restored','place'),('returned','view'),('next_view','next_view')]


def observe(s,ref,original_target):
    which,i,seed,moved=REQ[ref]
    if which=='P':
        desired=s._bodies[358,s.target_index] if moved else original_target
        if not np.array_equal(desired,s._bodies[i,s.target_index]):
            s._bodies[i,s.target_index]=desired;s._index=None
    g=getattr(s,'trace_graph',None);before=None if g is None else g.n_recordings
    guard();t=time.perf_counter();cpu=time.thread_time();s._frame(i);im=s._render(0,seed);dr.sync_thread()
    elapsed=time.perf_counter()-t;cput=time.thread_time()-cpu
    assert im.dtype==np.uint8 and im.shape==(240,320,3)
    rays,_=s._sc.sensors()[0].sample_ray(0,.5,s.pixel_centers,mi.Point2f(.5));hit=s._sc.ray_intersect_preliminary(rays)
    mask=np.asarray(hit.instance==s.target_shape).reshape(240,320).copy();dr.sync_thread()
    return dict(im=im,mask=mask,pose=(sha(s._links[i]),sha(s._bodies[i])),wall_s=elapsed,cpu_s=cput,
                n_before=before,n_after=None if g is None else g.n_recordings)


def log(arm,label,r):
    emit(stage='observation',arm=arm,name=label,rgb_sha=sha(r['im']),mask_sha=sha(r['mask']),target_pixels=int(r['mask'].sum()),
         pose_sha=r['pose'],wall_s=r['wall_s'],cpu_s=r['cpu_s'],recordings_before=r['n_before'],recordings_after=r['n_after'])


def candidate(paths):
    scenes={};result={};original=None
    for label,ref in SEQUENCE:
        which=REQ[ref][0]
        if which not in scenes:
            scenes[which],cost=open_scene(ReplayWristScene,paths[which]);emit(stage='build',arm='B',scene=which,**cost)
            if which=='P':original=scenes[which]._bodies[490,scenes[which].target_index].copy()
        r=result[label]=observe(scenes[which],ref,original);log('B',label,r)
    return result


def stock_scene(which,path,ref_order,B):
    s,cost=open_scene(w.DenseWristScene,path);emit(stage='build',arm='stock',scene=which,**cost)
    original=s._bodies[490,s.target_index].copy() if which=='P' else None;refs={}
    for key in ref_order:
        a0=observe(s,key,original);log('A0',key,a0)
        a1=observe(s,key,original);log('A1',key,a1)
        rep=image_diff(a0['im'],a1['im'])
        for label,ref in SEQUENCE:
            if ref!=key:continue
            b=B[label];d=image_diff(a0['im'],b['im']);fields=(b['pose']==a0['pose']==a1['pose'] and np.array_equal(b['mask'],a0['mask']) and np.array_equal(a1['mask'],a0['mask']))
            passed=fields and near_repeat(rep,d)
            emit(stage='resource_quality',name=label,stock_repeat=rep,candidate=d,mask_pose_exact=fields,passed=passed)
            if not passed:raise SystemExit(3)
        refs[key]=a0
    return refs


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode_root',type=Path);a=p.parse_args()
    if platform.system()!='Darwin' or 'metal_ad_rgb' not in mi.variants():raise RuntimeError('native Metal required')
    assert mi.__version__=='3.9.1' and dr.__version__=='1.5.0';mi.set_variant('metal_ad_rgb');mi.set_log_level(mi.LogLevel.Error)
    base=mi.load_dict
    def load(spec,*v,**kw):
        if spec.get('type')=='scene':
            it=spec['integrator'];assert(it['type'],it['max_depth'],it['rr_depth'],it['samples_per_pass'])==('path',12,5,256)
        return base(spec,*v,**kw)
    mi.load_dict=load
    paths={'V':a.episode_root/'E-000-1733-view','P':a.episode_root/'E-heldleaf-1736-place'}
    emit(source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PROFILES,text=True).strip(),variant=mi.variant(),spp=1024,pass_spp=256,frame_wh=[320,240])
    B=candidate(paths);release()
    ref=stock_scene('V',paths['V'],['view','next_view'],B);release()
    ref.update(stock_scene('P',paths['P'],['place','moved'],B));release()
    for label,right,wrong,is_as in [('moved','moved','place',True),('restored','place','moved',True),('returned','view','place',False),('next_view','next_view','view',False)]:
        roi=(ref[right]['mask'] ^ ref[wrong]['mask']) if is_as else np.ones((240,320),bool)
        if roi.sum()<16:emit(stage='invalid_roi',name=label,roi_pixels=int(roi.sum()));raise SystemExit(3)
        c=image_diff(ref[right]['im'][roi],ref[wrong]['im'][roi]);actual=image_diff(B[label]['im'][roi],ref[right]['im'][roi]);stale=image_diff(B[label]['im'][roi],ref[wrong]['im'][roi])
        ok=c['max_code']>=2 and c['different_channels']>=.01*3*roi.sum() and stale['mae']>=100*max(actual['mae'],1e-6)
        emit(stage='counterfactual',name=label,roi_pixels=int(roi.sum()),stock_contrast=c,correct=actual,wrong=stale,passed=bool(ok))
        if not ok:raise SystemExit(3)
    emit(complete=True,resource_state_valid=True)


if __name__=='__main__':main()
