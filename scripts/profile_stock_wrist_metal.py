"""Fresh stock wrist RGB attribution, native Metal only. No renderer or trainer patch.

Use three separate matched processes: plain, history, and optionally stacks.
Each opens the same scene once and chooses each new pose after the previous
fresh readback. History isolates Metal command buffers and can perturb timing.
Never add CPU time or timestamped buffer durations to wall time.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import time

import drjit as dr
import mitsuba as mi
import numpy as np
import psutil
from so101.control_model.dense_wrist import DenseWristScene
from so101.live_dense_photo import PROFILES


def emit(**fields):
    print(json.dumps(fields, allow_nan=False, sort_keys=True), flush=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def clock():
    return time.perf_counter(), time.thread_time(), time.process_time()


def elapsed(t):
    return dict(zip(('wall_s','main_thread_cpu_s','process_cpu_s'), (b-a for a,b in zip(t,clock()))))


def phase(metrics,key,fn,*a,**kw):
    t = clock()
    v = fn(*a,**kw)
    metrics[key] = elapsed(t)
    return v


def summarize(h):
    # Timestamps of isolated cmd buffers: aggregate GPU spans, NOT driver
    # dispatch time, timestamps of individual rays, or an additive wall split.
    output = []
    for e in h:
        if e['backend'] != dr.JitBackend.Metal:
            raise RuntimeError(f"unexpected kernel backend: {e['backend']}")
        row = dict(type=e['type'].name, n=e['size'], device_buffer_ms=e['execution_time'])
        if e['type']==dr.KernelType.JIT:
            row.update(hash=e['hash'], ir_ops=e['operation_count'], input_count=e['input_count'],
                       output_count=e['output_count'], codegen_ms=e['codegen_time'], compile_ms=e['backend_time'],
                       cache_hit=bool(e['cache_hit']), cache_disk=bool(e['cache_disk']),
                       ir_contains_intersection='.intersect(' in e['ir'].getvalue())
        output.append(row)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('episode',type=Path)
    p.add_argument('--mode',required=True,choices=('plain','history','stacks'))
    p.add_argument('--sample-file',type=Path, help='unique absolute host path; required only with stacks')
    a = p.parse_args()
    if platform.system()!='Darwin' or 'metal_ad_rgb' not in mi.variants():
        raise RuntimeError('requires native Darwin Metal; no fallback')
    assert mi.__version__=='3.9.1' and dr.__version__=='1.5.0'
    if a.mode=='stacks' and (not a.sample_file or not a.sample_file.is_absolute() or a.sample_file.exists()):
        p.error('stacks needs a new, absolute --sample-file')
    if a.mode!='stacks' and a.sample_file:
        p.error('--sample-file is only used for stacks')
    mi.set_variant('metal_ad_rgb')
    mi.set_log_level(mi.LogLevel.Error)
    load0, render0 = mi.load_dict, mi.render
    def load(spec,*args,**kw):
        if spec.get('type')=='scene':
            integ=spec['integrator']
            assert (integ['type'],integ['max_depth'],integ['rr_depth'],integ['samples_per_pass'])==('path',12,5,256)
        return load0(spec,*args,**kw)
    mi.load_dict=load
    def render(*args,**kw):
        assert kw['sensor']==0 and kw['spp']==1024 and kw['seed']==1108+i
        img=phase(metrics,'mi_render_inclusive',render0,*args,**kw)
        phase(metrics,'post_return_eval',dr.eval,img)
        phase(metrics,'post_return_flush',dr.flush_thread)
        phase(metrics,'post_return_sync',dr.sync_thread)
        return img
    mi.render=render
    prof=PROFILES/'pile_pathtrace_v1.json'
    with (a.episode/'episode.npz').open('rb') as f:
        episode_sha=hashlib.file_digest(f,'sha256').hexdigest()
    emit(mode=a.mode, source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PROFILES,text=True).strip(),
         episode_sha=episode_sha,profile_sha=sha(prof.read_bytes()),rig_sha=sha((PROFILES/'dense_arm_visual_v1.npz').read_bytes()),
         variant=mi.variant(),mitsuba=mi.__version__,drjit=dr.__version__,image_wh=[320,240],spp=1024,pass_spp=256,
         main_pid=os.getpid(),os=platform.platform())
    t=clock()
    scene=DenseWristScene.open(a.episode,variant='metal_ad_rgb')
    dr.sync_thread()
    emit(build=elapsed(t),parts=len(scene._bodies[0]),rig=len(scene._rig['geoms']))
    assert scene._profile['samples']==1024 and len(scene._sc.sensors())==1
    i=50
    for ordinal in range(3):
        if psutil.virtual_memory().available < 12*2**30 or psutil.Process().memory_info().rss > 52*2**30:
            raise MemoryError('native headroom guard')
        metrics={}
        t=clock()
        scene._frame(i); dr.sync_thread()
        metrics['pose_update']=elapsed(t)
        proc=None
        if a.mode=='stacks' and ordinal==2:
            # Unprivileged sampling of THIS benchmark PID only. If sampling
            # is unavailable report the failure; never elevate or attach elsewhere.
            proc=subprocess.Popen(['/usr/bin/sample',str(os.getpid()),'5','5','-file',str(a.sample_file)],
                                  stdout=subprocess.DEVNULL)
        dr.kernel_history_clear()
        dr.set_flag(dr.JitFlag.KernelHistory,a.mode=='history')
        start=clock()
        try:
            img=scene.render_wrist(i)
            dr.sync_thread()
            rgb=elapsed(start)
        finally:
            dr.set_flag(dr.JitFlag.KernelHistory,False)
        assert img.shape==(240,320,3) and img.dtype==np.uint8
        # All durations above are over actual rendering; collect profiling
        # metadata, hash images and wait for optional stack sampler afterwards.
        rows=summarize(dr.kernel_history()) if a.mode=='history' else []
        sampler_rc=None if proc is None else proc.wait(timeout=20)
        advance=1+int(img[120,160,1]>=128)
        emit(ordinal=ordinal,frame=i,seed=1108+i,advance=advance,pose_sha=[sha(scene._bodies[i].tobytes()),sha(scene._links[i].tobytes())],
             rgb_sha=sha(img.tobytes()),rgb_call=rgb,phases=metrics,kernels=rows,sampler_rc=sampler_rc,
             process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        i+=advance
    del scene
    gc.collect()
    emit(complete=True)


if __name__=='__main__':
    main()
