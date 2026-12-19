"""Bounded one-scene replay trials. Emit useful comparisons after every stock frame.

One case per fresh process; B first. No full-stock preamble or cross-scene
registry expansion. Prior switch/restore receipts are context, not parity.
"""
import argparse
import gc
import subprocess
import platform
import time
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np
import so101.control_model.dense_wrist as wrist
from so101.experimental_wrist_replay import ReplayWristScene
from so101.live_dense_photo import PROFILES
from test_wrist_graph_metal import emit,guard,open_scene,release,sha,image_diff,near_repeat

CASES={'wrist':('E-000-1733-view',63),'target':('E-heldleaf-1736-place',155),'jaw':('E-heldleaf-1736-place',508)}


def run(cls,path,start,arm,refs,case):
    s,build=open_scene(cls,path);emit(stage='build',arm=arm,**build)
    frames=[(start,1108+start),(start+1,1108+start),(start+1,1109+start),(start+2,1110+start),(start+3,1111+start)]
    out=[]
    for ordinal,(i,seed) in enumerate(frames):
        guard(); g=getattr(s,'trace_graph',None);before=None if g is None else g.n_recordings
        t=time.perf_counter();cpu=time.thread_time();s._frame(i);im=s._render(0,seed);dr.sync_thread()
        wall=time.perf_counter()-t;cput=time.thread_time()-cpu
        after=None if g is None else g.n_recordings
        assert im.shape==(240,320,3) and im.dtype==np.uint8
        pose=[sha(s._bodies[i]),sha(s._links[i])]
        # Primary-hit masks only as independent diagnostic; no future labels, no
        # priming of the graph before the current RGB. Excluded from frame time.
        rays,_=s._sc.sensors()[0].sample_ray(0,.5,s.pixel_centers,mi.Point2f(.5));hit=s._sc.ray_intersect_preliminary(rays)
        target=np.asarray(hit.instance==s.target_shape).reshape(240,320).copy();jaw=None
        if case=='jaw':
            jaws=[x for x in s._rig['geoms'] if x['link']==5];assert len(jaws)==1
            shape=next(z for z in s._sc.shapes() if z.id()==f'r{jaws[0]["id"]}');jaw=np.asarray(hit.instance==shape).reshape(240,320).copy()
        row=dict(im=im,pose=pose,target=target,jaw=jaw,wall=wall,cpu=cput,before=before,after=after)
        out.append(row)
        emit(stage='frame',arm=arm,ordinal=ordinal,frame=i,seed=seed,pose_sha=pose,rgb_sha=sha(im),target_sha=sha(target),jaw_sha=None if jaw is None else sha(jaw),recording_before=before,recording_after=after,wall_s=wall,cpu_s=cput)
        if refs:
            cand=refs[0][ordinal];d=image_diff(im,cand['im']);fields=(pose==cand['pose'] and np.array_equal(target,cand['target']) and np.array_equal(jaw,cand['jaw']))
            emit(stage='partial_comparison',stock_arm=arm,ordinal=ordinal,mask_pose_exact=fields,candidate=d)
            if not fields or d['max_code']>1 or d['different_channels']>23:
                # Provide a same-state repeat before rejecting a gross outlier.
                repeat=s._render(0,seed);dr.sync_thread();rep=image_diff(im,repeat)
                emit(stage='rejected',ordinal=ordinal,fields=fields,candidate=d,stock_repeat=rep);raise SystemExit(3)
            if len(refs)==2:
                a=refs[1][ordinal];rep=image_diff(im,a['im']);delta=image_diff(a['im'],cand['im']);passed=near_repeat(rep,delta)
                emit(stage='matched',ordinal=ordinal,frame=i,stock_repeat=rep,candidate=delta,passed=passed,stock_wall_s=[a['wall'],wall],candidate_wall_s=cand['wall'],recording_before=cand['before'],recording_after=cand['after'])
                if not passed:raise SystemExit(3)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode_root',type=Path);p.add_argument('--case',choices=CASES,required=True);a=p.parse_args()
    if platform.system()!='Darwin' or 'metal_ad_rgb' not in mi.variants():raise RuntimeError('native Metal required')
    assert mi.__version__=='3.9.1' and dr.__version__=='1.5.0';mi.set_variant('metal_ad_rgb');mi.set_log_level(mi.LogLevel.Error)
    load0=mi.load_dict
    def load(spec,*v,**kw):
        if spec.get('type')=='scene':
            it=spec['integrator'];assert(it['type'],it['max_depth'],it['rr_depth'],it['samples_per_pass'])==('path',12,5,256)
        return load0(spec,*v,**kw)
    mi.load_dict=load
    name,start=CASES[a.case];path=a.episode_root/name
    emit(case=a.case,episode=name,source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PROFILES,text=True).strip(),variant=mi.variant(),spp=1024,pass_spp=256,frame_wh=[320,240])
    arms=[]
    for arm,cls in [('B',ReplayWristScene),('A0',wrist.DenseWristScene),('A1',wrist.DenseWristScene)]:
        arms.append(run(cls,path,start,arm,arms,a.case));release()
    b,stock,_=arms
    for old,new,kind in [(0,1,'pose'),(1,2,'seed')]:
        roi=np.ones((240,320),bool)
        if kind=='pose' and a.case=='jaw':roi=stock[old]['jaw'] & stock[new]['target']
        if kind=='pose' and a.case=='target':roi=stock[old]['target'] ^ stock[new]['target']
        if roi.sum()<16:emit(stage='invalid_roi',kind=kind,pixels=int(roi.sum()));raise SystemExit(3)
        stale=stock[old]['im'][roi];correct=stock[new]['im'][roi];got=b[new]['im'][roi]
        w=image_diff(stale,got);r=image_diff(correct,got);contrast=image_diff(stale,correct)
        ok=contrast['max_code']>=2 and contrast['different_channels']>=.01*stale.size and w['mae']>=100*max(1e-6,r['mae'])
        emit(stage='counterfactual',kind=kind,roi_pixels=int(roi.sum()),correct=r,wrong=w,stock_contrast=contrast,passed=bool(ok))
        if not ok:raise SystemExit(3)
    warm=all(r['before']==r['after'] and r['after']>0 for r in b[-2:]);emit(stage='complete',state_valid=True,warm_reuse=warm,case=a.case)
    if not warm:raise SystemExit(3)


if __name__=='__main__':main()
