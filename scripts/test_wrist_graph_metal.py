"""Correctness-first native experiment; no trainer imports, disk image cache or quality overrides.

Run only at an owner-coordinated idle boundary. The first experiment is the
candidate so unsupported recording fails before any long baseline workload.
State discrimination and quality relative to repeated stock are mandatory;
byte equality is diagnostic only. Optional timing follows the state gate.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import drjit as dr
import mitsuba as mi
import numpy as np
import psutil
import so101.control_model.dense_wrist as wrist
from so101.experimental_wrist_replay import ReplayWristScene
from so101.live_dense_photo import PROFILES

# Same camera/arm + same seed for target movement, recorded PLACE target pose
# borrowed from frame 358 only for this adversarial stale-AS test. Never a
# training example or a performance input. All other states are unmodified.
PROBES = [
    ('view_initial', 'V',63,1171,False),
    ('view_move',    'V',64,1171,False),  # adjacent wrist motion, unchanged seed
    ('view_seed',    'V',64,1172,False),
    ('target_before','P',155,1263,False),
    ('target_after', 'P',156,1263,False),  # adjacent target motion with near-stationary wrist
    ('jaw_before',   'P',508,1616,False),
    ('jaw_after',    'P',509,1616,False),  # adjacent opening jaw reveals target pixels
    ('place_initial','P',490,1598,False),
    ('place_objmove','P',490,1598,True),
    ('place_restore','P',490,1598,False),
    ('view_return',  'V',64,1172,False),
    ('view_next',    'V',65,1173,False),
]


def emit(**fields):
    print(json.dumps(fields, allow_nan=False, sort_keys=True), flush=True)


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def guard():
    if psutil.virtual_memory().available < 12*2**30 or psutil.Process().memory_info().rss > 52*2**30:
        raise MemoryError('native headroom guard')


def timed(fn,*a,**kw):
    t=time.perf_counter();cpu=time.thread_time()
    v=fn(*a,**kw);dr.sync_thread()
    return v,dict(wall_s=time.perf_counter()-t,main_cpu_s=time.thread_time()-cpu)


def image_diff(a,b):
    d=abs(a.astype(np.int16)-b.astype(np.int16))
    return dict(max_code=int(d.max()),different_channels=int(np.count_nonzero(d)),mae=float(d.mean()))


def open_scene(cls, path):
    guard()
    s,t=timed(cls.open,path,variant='metal_ad_rgb')
    assert mi.variant()=='metal_ad_rgb' and s._profile['samples']==1024 and len(s._sc.sensors())==1
    return s,t


def probes(cls,paths,arm,completed_arms=()):
    scenes={}
    out={}
    original_box=wrist.oriented_box_from_mask
    masks=[]
    def capture(mask):
        masks.append(mask.copy())
        return original_box(mask)
    wrist.oriented_box_from_mask=capture
    try:
        for name,which,frame,seed,objmove in PROBES:
            guard()
            if which not in scenes:
                scenes[which],_=open_scene(cls,paths[which])
                if which=='P':
                    original_pose=scenes[which]._bodies[490,scenes[which].target_index].copy()
            s=scenes[which]
            if which=='P' and frame==490:
                new=s._bodies[358,s.target_index] if objmove else original_pose
                if not np.array_equal(s._bodies[frame,s.target_index],new):
                    s._bodies[frame,s.target_index]=new
                    s._index=None  # production pose updater must apply the changed instance
            start=time.perf_counter();cpu=time.thread_time()
            s._frame(frame);dr.sync_thread()
            count0=getattr(getattr(s,'trace_graph',None),'n_recordings',None)
            # The reference query is AFTER the RGB result, not a way to update
            # a captured acceleration owner/film before the candidate runs.
            im=s._render(0,seed);dr.sync_thread()
            latency=dict(wall_s=time.perf_counter()-start,main_cpu_s=time.thread_time()-cpu)
            assert im.shape==(240,320,3) and im.dtype==np.uint8
            masks.clear(); labels=s.wrist_labels(frame);dr.sync_thread()
            jaw=None
            if name in ('jaw_before','jaw_after'):
                js=[g for g in s._rig['geoms'] if g['link']==5];assert len(js)==1
                shape=next(z for z in s._sc.shapes() if z.id()==f'r{js[0]["id"]}')
                rays,_=s._sc.sensors()[0].sample_ray(0,.5,s.pixel_centers,mi.Point2f(.5))
                hit=s._sc.ray_intersect_preliminary(rays);jaw=np.asarray(hit.instance==shape).reshape(240,320).copy()
            out[name]=dict(im=im, masks=list(masks), labels=labels, poses=[sha(s._bodies[frame]),sha(s._links[frame])],jaw=jaw,latency=latency,recording_before=count0,recording_after=getattr(getattr(s,'trace_graph',None),'n_recordings',None))
            emit(stage='state_probe',arm=arm,name=name,scene=which,frame=frame,seed=seed,
                 pose_sha=out[name]['poses'],rgb_sha=sha(im),labels=labels,mask_hashes=[sha(m) for m in masks],
                 target_pixels=int(masks[0].sum()),recordings_before=count0,
                 recordings_after=getattr(getattr(s,'trace_graph',None),'n_recordings',None))
            # Preserve quantitative correctness progress before a bounded job
            # exits; hashes alone cannot distinguish roundoff from stale RGB.
            if completed_arms:
                c=image_diff(im,completed_arms[0][name]['im'])
                fields=(labels==completed_arms[0][name]['labels'] and out[name]['poses']==completed_arms[0][name]['poses'] and all(np.array_equal(x,y) for x,y in zip(masks,completed_arms[0][name]['masks'])))
                rep=image_diff(im,completed_arms[1][name]['im']) if len(completed_arms)>1 else None
                emit(stage='partial_quality',name=name,against=arm,candidate=c,stock_repeat=rep,fields_match=fields)
                if arm=='A0' and (not fields or c['max_code']>1 or c['different_channels']>23):
                    # No possible stock-repeat count can satisfy the outer
                    # guard. Obtain a real same-state stock repeat before
                    # rejecting, without waiting for every other probe.
                    repeated=s._render(0,seed);dr.sync_thread()
                    d=image_diff(im,repeated)
                    emit(stage='early_state_rejection',name=name,candidate=c,stock_repeat=d,fields_match=fields)
                    if not fields or not near_repeat(d,c): raise SystemExit(3)
    finally:
        wrist.oriented_box_from_mask=original_box
        scenes.clear()
    return out


def near_repeat(stock_repeat,candidate):
    # The existing stock/stock native runs differed by sparse single codes.
    # Allow sparse roundoff up to twice the previously observed four-channel
    # envelope, or 4x this run's repeat plus four, capped at 0.01% of channels.
    return (stock_repeat['max_code']<=1 and stock_repeat['different_channels']<=23 and
            candidate['max_code']<=1 and candidate['different_channels']<=min(23,max(8,4*stock_repeat['different_channels']+4)))


def compare(B,A0,A1):
    quality=True; exact=True; all_fields=True
    for name in A0:
        a,r,b=A0[name],A1[name],B[name]
        d0=image_diff(a['im'],r['im']);d=image_diff(a['im'],b['im'])
        fields=(a['poses']==r['poses']==b['poses'] and a['labels']==r['labels']==b['labels'] and
                len(a['masks'])==len(b['masks'])==len(r['masks']) and
                all(np.array_equal(x,y) and np.array_equal(x,z) for x,y,z in zip(a['masks'],r['masks'],b['masks'])) and
                np.array_equal(a['jaw'],b['jaw']) and np.array_equal(a['jaw'],r['jaw']))
        # Tiny-error guard only for stale-state diagnostics, NOT image parity
        # or adoption. Reject a diffuse small bias as well as a large outlier.
        quality &= near_repeat(d0,d); exact &= not d['different_channels'] and not d0['different_channels'];all_fields &= fields
        emit(stage='quality',name=name,stock_repeat=d0,candidate=d,mask_labels_pose_exact=fields)
    state=True
    for mode,old,new in [('pose','view_initial','view_move'),('seed','view_move','view_seed'),
                        ('switch','view_seed','target_before'),('target_motion','target_before','target_after'),
                        ('jaw_uncover','jaw_before','jaw_after'),('as','place_initial','place_objmove'),
                        ('as_restore','place_objmove','place_restore'),('switch_back','place_restore','view_return')]:
        region=np.ones((240,320),dtype=bool)
        if mode.startswith('as') or mode=='target_motion':
            region=np.logical_xor(A0[old]['masks'][0],A0[new]['masks'][0])
        elif mode=='jaw_uncover':
            region=A0[old]['jaw'] & A0[new]['masks'][0]
        if region.sum()<16:
            emit(stage='unusable_contrast',mode=mode,roi_pixels=int(region.sum()));state=False;continue
        old_ref=A0[old]['im'][region];new_ref=A0[new]['im'][region];got=B[new]['im'][region]
        contrast=image_diff(old_ref,new_ref);wrong=image_diff(old_ref,got);right=image_diff(new_ref,got)
        # This contrast must positively discriminate from the WRONG stale
        # result. Compare on target-mask XOR specifically for stale-TLAS tests.
        passed=(contrast['different_channels']>=.01*old_ref.size and contrast['max_code']>=2 and
                wrong['mae']>=100*max(right['mae'],1e-6))
        emit(stage='counterfactual',mode=mode,roi_pixels=int(region.sum()),stock_contrast=contrast,
             candidate_to_stale=wrong,candidate_to_correct=right,passed=bool(passed))
        state &= bool(passed)
    return bool(state and quality and all_fields), bool(exact and all_fields)


def stream(cls,path,tag):
    s,build=open_scene(cls,path);emit(stage='build',arm=tag,**build)
    # Causal selection uses only the newly returned full-quality RGB. Probe
    # outputs and validation references never feed this stream.
    i=50;rows=[]
    for ordinal in range(5):
        guard(); g=getattr(s,'trace_graph',None);before=None if g is None else g.n_recordings
        im,t=timed(s.render_wrist,i)
        after=None if g is None else g.n_recordings
        advance=1+int(im[120,160,1]>=128)
        emit(stage='latency',arm=tag,ordinal=ordinal,frame=i,seed=1108+i,advance=advance,
             pose_sha=[sha(s._bodies[i]),sha(s._links[i])],rgb_sha=sha(im),recordings_before=before,recordings_after=after,
             peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**t)
        rows.append((i,im,before,after));i+=advance
    return rows


def release():
    gc.collect();dr.sync_thread();dr.flush_malloc_cache()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('episode_root',type=Path,help='overnight-20261218/E')
    p.add_argument('--timing-after-state-gate',action='store_true')
    a=p.parse_args()
    if platform.system()!='Darwin' or 'metal_ad_rgb' not in mi.variants():
        raise RuntimeError('requires native Darwin Metal; no fallback')
    assert mi.__version__=='3.9.1' and dr.__version__=='1.5.0'
    mi.set_variant('metal_ad_rgb');mi.set_log_level(mi.LogLevel.Error)
    base_load=mi.load_dict
    def load(spec,*args,**kw):
        if spec.get('type')=='scene':
            integ=spec['integrator'];assert (integ['type'],integ['max_depth'],integ['rr_depth'],integ['samples_per_pass'])==('path',12,5,256)
        return base_load(spec,*args,**kw)
    mi.load_dict=load
    paths={'V':a.episode_root/'E-000-1733-view','P':a.episode_root/'E-heldleaf-1736-place'}
    def digest(path):
        with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    emit(source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PROFILES,text=True).strip(),
         episodes={k:digest(v/'episode.npz') for k,v in paths.items()},rig=digest(PROFILES/'dense_arm_visual_v1.npz'),
         profile=digest(PROFILES/'pile_pathtrace_v1.json'),spp=1024,pass_spp=256,variant=mi.variant(),
         mitsuba=mi.__version__,drjit=dr.__version__,timing_requested=a.timing_after_state_gate)
    result=[]
    for tag,cls in [('B',ReplayWristScene),('A0',wrist.DenseWristScene),('A1',wrist.DenseWristScene)]:
        emit(stage='starting_probes',arm=tag)
        result.append(probes(cls,paths,tag,result));release()
    state,exact=compare(*result)
    emit(stage='state_gate',state_discrimination_pass=state,byte_exact_observed=exact)
    if not state:
        raise SystemExit(3)
    if a.timing_after_state_gate:
        for tag,arm in zip(('B','A0','A1'),result):
            for name in ('view_move','target_after','jaw_after','view_return','view_next'):
                r=arm[name];emit(stage='checked_adjacent_latency',arm=tag,name=name,pose_sha=r['poses'],
                    recordings_before=r['recording_before'],recordings_after=r['recording_after'],**r['latency'])
    del result
    timing_ok=None
    if a.timing_after_state_gate:
        runs=[]
        for tag,cls in [('A0',wrist.DenseWristScene),('B',ReplayWristScene),('A1',wrist.DenseWristScene)]:
            runs.append(stream(cls,paths['V'],tag));release()
        timing_ok=True
        for x,y,z in zip(*runs):
            if not (x[0]==y[0]==z[0]):
                raise ValueError('timing arms selected different moving observations')
            rep=image_diff(x[1],z[1]);candidate=image_diff(x[1],y[1]);
            emit(stage='latency_quality',frame=x[0],stock_repeat=rep,candidate=candidate)
            timing_ok &= near_repeat(rep,candidate)
            exact &= rep['different_channels']==0 and candidate['different_channels']==0
        replayed=all(before==after and after>0 for _,_,before,after in runs[1][-2:])
        timing_ok &= replayed
        emit(stage='latency_gate',last_two_without_rerecording=replayed,timing_state_guard=bool(timing_ok))
    emit(complete=True,state_gate=state,byte_exact_observed=bool(exact),timing_state_guard=timing_ok)
    raise SystemExit(3 if timing_ok is False else 0)


if __name__=='__main__':
    main()
