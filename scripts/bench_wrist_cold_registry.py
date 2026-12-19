"""Native cold/rebind experiment, no trainer or disk pixel cache.

Shared: two persistent scenes in ONE spawned renderer process. Isolated: one
spawned persistent process per scene (at most two). A controller sends one
request at a time; no concurrent tracing. Both arms return full RGB over the
same local pipe. Child cleanup is bounded; no servers/detached processes.
"""
import argparse
import ctypes as C
import gc
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import subprocess
import threading
import time
import traceback

import numpy as np
import psutil


def emit(**k):print(json.dumps(k,sort_keys=True,allow_nan=False),flush=True)
def sha(a):return hashlib.sha256(a.tobytes()).hexdigest()


class Usage(C.Structure):  # public Darwin rusage_info_v0, sys/resource.h
    _fields_=[('uuid',C.c_uint8*16)]+[(s,C.c_uint64) for s in ('user','sys','pkg','intr','pageins','wired','resident','footprint','start','exit')]


class Memory:
    def __init__(self,arm):
        self.arm=arm
        f=self.usage=C.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage
        f.argtypes=[C.c_int,C.c_int,C.c_void_p];f.restype=C.c_int
        self.me=psutil.Process();self.stop=threading.Event();self.bad=None;self.dual=False
        self.peak={};self.count=0;self.missed=0;self.max_gap=0.;self.last=None
        self.sample();self.thread=threading.Thread(target=self.monitor,daemon=True);self.thread.start()
    def sample(self):
        now=time.monotonic()
        if self.last is not None:self.max_gap=max(self.max_gap,now-self.last)
        self.last=now; rss=phys=0; pids=[]
        for p in [self.me,*self.me.children(recursive=True)]:
            info=Usage()
            try:r=p.memory_info().rss
            except psutil.NoSuchProcess:self.missed+=1;return
            if self.usage(p.pid,0,C.byref(info))!=0:
                self.missed+=1
                if p.pid==self.me.pid:raise RuntimeError('own Darwin physical footprint unavailable')
                return
            rss+=r;phys+=info.footprint;pids.append(p.pid)
        self.count+=1
        for key in (('all','both_resident') if self.dual else ('all',)):
            old=self.peak.setdefault(key,dict(rss_bytes=0,physical_footprint_bytes=0))
            if phys>old['physical_footprint_bytes']:old.update(physical_footprint_bytes=phys,pids_at_footprint_peak=pids)
            old['rss_bytes']=max(old['rss_bytes'],rss)
        if phys>14*2**30 or psutil.virtual_memory().available<12*2**30:self.bad='combined 14 GiB footprint cap or 12 GiB free headroom lost'
    def monitor(self):
        try:
            while not self.stop.wait(.1):self.sample()
        except Exception as e:self.bad=str(e)
    def check(self):
        if self.bad:raise MemoryError(self.bad)
    def close(self):
        self.stop.set();self.thread.join(2)
        emit(arm=self.arm,stage='aggregate_memory',sampled_peaks=self.peak,successful_samples=self.count,missed_samples=self.missed,max_interval_s=self.max_gap,
             scope='simultaneous sum of controller and its descendants; physical footprint and RSS sampled, not total system GPU usage')


def build(cls,path):
    import drjit as dr
    import mitsuba as mi
    import so101.live_dense_photo as core
    counts={};secs={}
    def wrap(fn,key):
        def call(*a,**kw):
            name=key(a) if callable(key) else key;t=time.perf_counter()
            try:return fn(*a,**kw)
            finally:counts[name]=counts.get(name,0)+1;secs[name]=secs.get(name,0.)+time.perf_counter()-t
        return call
    ld,mesh,part=mi.load_dict,core._mesh,core._Library.part
    def spec_type(args):
        spec=args[0]
        if spec.get('type')=='scene':
            it=spec['integrator'];assert (it['type'],it['max_depth'],it['rr_depth'],it['samples_per_pass'])==('path',12,5,256)
        return 'load_dict.'+spec['type']
    mi.load_dict=wrap(ld,spec_type);core._mesh=wrap(mesh,'mesh_inclusive');core._Library.part=wrap(part,'ldraw_part')
    t=time.perf_counter();cpu=time.thread_time()
    try:s=cls.open(path,variant='metal_ad_rgb');dr.sync_thread()
    finally:mi.load_dict=ld;core._mesh=mesh;core._Library.part=part
    return s,dict(build_s=time.perf_counter()-t,build_cpu_s=time.thread_time()-cpu,calls=counts,inclusive_host_call_s=secs)


def child(pipe,root,allowed):
    # The controller never imports Mitsuba or initializes Metal. Each spawned
    # child owns only its own scene(s), allocator and DrJit variant registry.
    try:
        import drjit as dr
        import mitsuba as mi
        from so101.experimental_wrist_replay import ReplayWristScene
        if platform.system()!='Darwin' or 'metal_ad_rgb' not in mi.variants():raise RuntimeError('native Metal required')
        assert mi.__version__=='3.9.1' and dr.__version__=='1.5.0';mi.set_variant('metal_ad_rgb');mi.set_log_level(mi.LogLevel.Error)
        # Read ONLY public largest-instance-id counters; never clear or mutate a registry.
        try:
            lib=C.CDLL(str(Path(dr.__file__).parent/'libdrjit-core.dylib'));bound=lib.jit_registry_id_bound
            bound.argtypes=[C.c_char_p,C.c_char_p];bound.restype=C.c_uint32
        except (OSError,AttributeError):
            bound=None  # some release wheels do not export this diagnostic API
        def bounds():
            if bound is None:return {'unavailable':'release wheel does not export registry bounds'}
            return {s:int(bound(b'metal_ad_rgb',s.encode())) for s in ('Shape','BSDF','Texture','Sensor')}
        scenes={};original_target=None;paths={'V':'E-000-1733-view','P':'E-heldleaf-1736-place'}
        pipe.send(('ok',dict(pid=os.getpid(),drjit=dr.__version__,mitsuba=mi.__version__)))
        while True:
            req=pipe.recv();op,key,*rest=req
            if op=='close':break
            if key not in allowed:raise ValueError('worker does not own requested scene')
            if op=='open':
                if key in scenes:raise ValueError('duplicate scene open')
                before=bounds();s,stats=build(ReplayWristScene,root/paths[key]);scenes[key]=s
                if key=='P':original_target=s._bodies[490,s.target_index].copy()
                pipe.send(('ok',dict(**stats,registry_before=before,registry_after=bounds(),parts=len(s._bodies[0]))));continue
            s=scenes[key]
            if op=='info':pipe.send(('ok',dict(bounds=bounds(),recordings=s.trace_graph.n_recordings)));continue
            if op=='render':
                frame,seed,displace=rest;g=s.trace_graph;nb=g.n_recordings;t=time.perf_counter();cpu=time.thread_time()
                if key=='P' and frame==490:
                    pose=s._bodies[358,s.target_index] if displace else original_target
                    if not np.array_equal(s._bodies[490,s.target_index],pose):
                        s._bodies[490,s.target_index]=pose;s._index=None
                s._frame(frame);im=s._render(0,seed);dr.sync_thread();wall=time.perf_counter()-t;cpu=time.thread_time()-cpu
                assert im.shape==(240,320,3) and im.dtype==np.uint8
                pipe.send(('ok',dict(im=im,worker_wall_s=wall,worker_cpu_s=cpu,before=nb,after=g.n_recordings,
                                     pose=[sha(s._links[frame]),sha(s._bodies[frame])])));continue
            if op=='mask':
                frame,=rest;s._frame(frame);rays,_=s._sc.sensors()[0].sample_ray(0,.5,s.pixel_centers,mi.Point2f(.5));hit=s._sc.ray_intersect_preliminary(rays)
                j=next(z for z in s._sc.shapes() if z.id()=='r42');targ=np.asarray(hit.instance==s.target_shape).reshape(240,320).copy();jaw=np.asarray(hit.instance==j).reshape(240,320).copy()
                pipe.send(('ok',dict(target=targ,jaw=jaw)));continue
            raise ValueError(op)
    except EOFError:pass
    except BaseException:
        try:pipe.send(('error',traceback.format_exc()))
        except Exception:pass
    finally:pipe.close()


class Worker:
    def __init__(self,root,keys,mem):
        self.mem=mem;mem.check();ctx=mp.get_context('spawn');self.conn,end=ctx.Pipe();t=time.perf_counter()
        self.process=ctx.Process(target=child,args=(end,root,keys),daemon=True);self.process.start();end.close()
        try:self.ready=self.recv(60);self.start_s=time.perf_counter()-t
        except BaseException:self.close();raise
    def recv(self,timeout):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            self.mem.check()
            if self.conn.poll(.1):
                code,v=self.conn.recv()
                if code!='ok':raise RuntimeError(v)
                return v
            if not self.process.is_alive():raise RuntimeError('renderer child exited')
        raise TimeoutError('bounded native RPC expired')
    def rpc(self,*req):
        self.mem.check();t=time.perf_counter();self.conn.send(req);v=self.recv(160);return v,time.perf_counter()-t
    def close(self):
        try:self.conn.send(('close',None))
        except (BrokenPipeError,EOFError,OSError):pass
        self.conn.close();self.process.join(3)
        if self.process.is_alive():self.process.terminate();self.process.join(2)
        if self.process.is_alive():self.process.kill();self.process.join(2)


# Prewarm V across changing poses/seeds BEFORE P is registered. Then return to
# a NEW V pose. Also test actual jaw disocclusion and an independent seed at P.
REQUESTS=[('v_first','V',63,1171),('v_move','V',64,1171),('v_seed','V',64,1172),('v_pre','V',65,1173),
          ('p_first','P',508,1616),('p_move','P',509,1616),('p_seed','P',509,1617),
          ('p_fixed','P',490,1598),('p_displaced','P',490,1598),('p_restore','P',490,1598),
          ('v_return','V',66,1174),('v_next','V',67,1175),('p_return','P',510,1618)]


def diff(a,b):
    v=abs(a.astype(np.int16)-b.astype(np.int16));return dict(max_code=int(v.max()),different_channels=int(np.count_nonzero(v)),mae=float(v.mean()))


def run(arm,root,ref):
    workers=[];owner={};imgs={};mem=Memory(arm);seed_pairs=[]
    try:
        for label,key,frame,seed in REQUESTS:
            if key not in owner:
                if key=='V' or arm=='isolated':
                    worker=Worker(root,(key,) if arm=='isolated' else ('V','P'),mem);workers.append(worker)
                    emit(arm=arm,stage='worker_ready',scene=key,spawn_to_ready_s=worker.start_s,**worker.ready)
                else:worker=owner['V']
                owner[key]=worker;meta,elapsed=worker.rpc('open',key);emit(arm=arm,stage='open',scene=key,open_rpc_s=elapsed,**meta)
                if key=='P':mem.dual=True
            # Counter query is OUTSIDE the timed RPC. Request wall includes pose
            # update, GPU trace/film/readback, IPC send and receive of RGB bytes.
            meta,_=owner[key].rpc('info',key)
            r,elapsed=owner[key].rpc('render',key,frame,seed,label=='p_displaced');im=r.pop('im'); masks,_=owner[key].rpc('mask',key,frame)
            imgs[label]=(im,masks,r['pose'],None)
            emit(arm=arm,stage='frame',name=label,scene=key,frame=frame,seed=seed,request_to_image_s=elapsed,rgb_sha=sha(im),
                 mask_sha={k:sha(v) for k,v in masks.items()},registry_before=meta['bounds'],**r)
            if label=='v_pre' and not (r['before']==r['after'] and r['after']>0):
                raise RuntimeError('VIEW was not demonstrably warm before PLACE creation')
            # Get same-state precision control at the important returns and the
            # disoccluding transition; repeated image is never a future input.
            if label in ('v_return','p_move','p_return'):
                repeat,_=owner[key].rpc('render',key,frame,seed,False);delta=diff(im,repeat['im']);seed_pairs.append((label,delta));imgs[label]=(im,masks,r['pose'],delta)
            if ref is not None:
                old,ms,pose,rep=ref[label];d=diff(old,im);fields=pose==r['pose'] and all(np.array_equal(ms[k],v) for k,v in masks.items())
                limit=min(23,max(8,4*rep['different_channels']+4)) if rep else 8
                ok=fields and d['max_code']<=1 and d['different_channels']<=limit
                emit(arm=arm,stage='numeric',name=label,comparison=d,mask_pose_exact=fields,passed=ok)
                if not ok:raise RuntimeError('comparison failed')
        for label,d in seed_pairs:
            emit(arm=arm,stage='repeat',name=label,delta=d)
            if d['max_code']>1 or d['different_channels']>23:raise RuntimeError('repeat unstable')
        return imgs
    finally:
        mem.dual=False
        for w in reversed(workers):w.close()
        mem.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode_root',type=Path);p.add_argument('--order',choices=('shared-isolated','isolated-shared'),default='shared-isolated');a=p.parse_args()
    if platform.system()!='Darwin':raise RuntimeError('native Darwin required')
    emit(source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).parent,text=True).strip(),order=a.order,frame_wh=[320,240],spp=1024,pass_spp=256,variant='metal_ad_rgb')
    first,second=a.order.split('-');ref=run(first,a.episode_root,None);gc.collect();got=run(second,a.episode_root,ref)
    # Compare pose and seed counterfactuals in the second arm against the first
    # qualified per-scene baseline; no lowering quality, no stale-image cache.
    for key,old,new in [('wrist','v_first','v_move'),('seed','v_move','v_seed'),('jaw','p_first','p_move'),('as_change','p_fixed','p_displaced'),('as_restore','p_displaced','p_restore'),('return','p_restore','v_return')]:
        roi=(ref[old][1]['jaw'] & ref[new][1]['target']) if key=='jaw' else np.ones((240,320),bool)
        if key.startswith('as_'):roi=ref[old][1]['target'] ^ ref[new][1]['target']
        if roi.sum()<16:raise ValueError('unusable ROI')
        right=diff(got[new][0][roi],ref[new][0][roi]);wrong=diff(got[new][0][roi],ref[old][0][roi]);contrast=diff(ref[new][0][roi],ref[old][0][roi])
        ok=contrast['max_code']>=2 and contrast['different_channels']>=.01*3*roi.sum() and wrong['mae']>=100*max(right['mae'],1e-6)
        emit(stage='contrast',kind=key,roi_pixels=int(roi.sum()),correct=right,stale=wrong,stock_contrast=contrast,passed=bool(ok))
        if not ok:raise RuntimeError('stale state not excluded')
    emit(complete=True)


if __name__=='__main__':main()
