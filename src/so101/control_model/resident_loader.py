"""Four persistent render owners; only verified SparsePass windows enter the bounded queue."""
from collections import Counter
import random
import threading
import time
from pathlib import Path
import torch
from torch.utils.data import default_collate
from .balanced_sparse import VERSION as OLD, balanced
from .dense_render_pool import DenseRenderPool
from .pile_training_loader import DatasetBridge
from .ready_shuffle import deep_bytes, keyed
from .resident_quota import TASKS
from .resident_any_ready import AnyReady, quotas
from .sparse_windows import SparsePass

VERSION='resident-four-sparse50-any32-v2'


def start_point(log, sparse, cursor):
    row=log['steps'][-1]; start=row['ordinal_start']; ws=row['pile_windows']; ep=ws[0]['sparse_pass']
    if row['next_ordinal']!=cursor or [w['ordinal'] for w in ws]!=list(range(start,cursor)) or len(ws)!=32 or any(w['sparse_pass']!=ep for w in ws):
        raise ValueError('inconsistent committed prefix')
    if log['ready_shuffle_contract']==VERSION:
        snap=log['ready_checkpoint_plan']; ledger=snap['ledger']; ids=[w['index'] for w in ws]
        if snap['epoch']!=ep or snap['cursor']!=cursor or ledger['cursor']!=cursor or set(ledger['ids'][-32:])!=set(ids):
            raise ValueError('ledger/model checkpoint mismatch')
        return ep,snap['pass_start'],ledger
    if log['ready_shuffle_contract']!=OLD: raise ValueError('unexpected sampler transition')
    plan,report=balanced(sparse,ep); consumed=[w['index'] for r in log['steps'] for w in r.get('pile_windows',[]) if w.get('sampler')==OLD and w['sparse_pass']==ep]; expected=[i for b in plan for t in TASKS for i in b[t]]
    if len(consumed)!=len(expected) or set(consumed)!=set(expected):raise ValueError('legacy pass is not fully committed')
    return ep+1,cursor,None


class ResidentLoader:
    reserve=2*1024**2
    limit=32*1024**2
    def __init__(self,schedule,cursor,dataset,catalog,log):
        self.s=SparsePass(schedule,dataset,catalog); self.binding=schedule.identity['index_binding_sha256']; self.cursor=cursor; self.base=log['sparse_phase_start_cursor']; self.seed=schedule.seed
        ep,start,ledger=start_point(log,self.s,cursor); self.newpass(ep,start,ledger)
        self.cv=threading.Condition(); self.ready={}; self.pending={}; self.packet_bytes=0; self.peak=0; self.invocations=0; self.staged=None; self.quit=False; self.err=None; self.began=time.monotonic()
        self.pool=DenseRenderPool(nslots=4,catalog=Path(catalog)/'collection.json'); self.bridge=DatasetBridge(dataset,self.pool); self.bridge.queue_uint8=True
        self.thread=threading.Thread(target=self.pump,daemon=True); self.thread.start()
    def newpass(self,ep,start,ledger):
        grouped,rep=self.s.select(ep); self.ep=ep; self.start=start; self.den=rep['selected_starts']; windows={i:(p,self.s.rows[i][3]) for p,ii in grouped.items() for i in ii}
        if len(windows)<32:raise ValueError('fewer than 32 disjoint windows in pass')
        self.q=AnyReady(windows,self.binding,ep,start,ledger)
    def pump(self):
        try:
            while True:
                with self.cv:
                    if self.quit:return
                    if self.staged is not None:self.cv.wait(.1);continue
                    if self.q.left<32:
                        assert not self.pending and not self.ready and not self.q.ready
                        self.newpass(self.ep+1,self.cursor,None)
                    for slot in range(4):
                        if slot in self.pending or self.packet_bytes+(1+len(self.pending))*self.reserve>self.limit:continue
                        ticket=self.q.issue(slot)
                        if ticket is None:continue
                        i=ticket[1];p,t=self.q.windows[i];seed=keyed(self.seed,VERSION,self.ep,i)&0xffffffff;self.invocations+=1
                        self.bridge.submit(slot,self.invocations,i,p,seed);self.pending[slot]=(ticket,time.monotonic(),seed)
                    self.peak=max(self.peak,self.packet_bytes+len(self.pending)*self.reserve)
                    if self.pending=={} and self.q.batch() is None:raise RuntimeError('no schedulable work within byte/command budget')
                    for slot,(ticket,st,seed) in list(self.pending.items()):
                        if time.monotonic()-st>360:raise TimeoutError(f'resident pile worker {slot}')
                        if not self.pool.poll_ready(slot):continue
                        p=self.bridge.receive(slot,timeout=10);now=time.monotonic();i=ticket[1];pile,t=self.q.windows[i];assert p['index']==i and p['pile_id']==pile and p['sample']['images'].dtype==torch.uint8
                        p.update(shuffle_epoch=self.ep,sparse_pass=self.ep,sparse_task=t,execution_lane=slot,worker_seed=seed,enqueued_monotonic=st,ready_monotonic=now,producer_token=p['ordinal'],recording=self.s.rows[i][1],source_frame_start=self.s.rows[i][4]);size=deep_bytes(p)
                        if size>self.reserve:raise MemoryError('render result exceeds reservation')
                        self.q.complete(slot,ticket);del self.pending[slot];self.ready[i]=p;self.packet_bytes+=size;self.cv.notify_all()
                    self.cv.wait(.005 if self.pending else .1)
        except BaseException as e:
            with self.cv:self.err=e;self.cv.notify_all()
    def get_batch(self,n):
        if n!=32:raise ValueError('physical batch 32 required')
        begin=time.monotonic()
        with self.cv:
            self.cv.wait_for(lambda:self.err is not None or self.q.batch() is not None)
            if self.err:raise RuntimeError('resident producer failed') from self.err
            if self.staged is not None:raise RuntimeError('uncommitted batch')
            ids=self.staged=self.q.batch();order=ids.copy();random.Random(keyed(self.seed,VERSION,'order',self.cursor)).shuffle(order);pk=[self.ready.pop(i) for i in order];now=time.monotonic();stats=dict(request_monotonic=begin,dequeue_monotonic=now,queue_wait_s=now-begin,ready_count_before_dequeue=len(self.q.ready),ready_bytes=self.packet_bytes,reserved_bytes=len(self.pending)*self.reserve,inflight=len(self.pending),capacity_bytes=self.limit,peak_accounted_bytes=self.peak,execution_lanes=4,sparse_pass=self.ep,sparse_phase_offset=self.cursor-self.base,pass_candidate_denominator=self.den,sampler=VERSION,**quotas(self.q.windows[i][1] for i in order));self.packet_bytes=sum(deep_bytes(p) for p in self.ready.values())
        union=set()
        for i in order:
            keys=self.s.intervals(i);assert len(keys)==50 and not keys&union;union.update(keys)
        batch=default_collate([p['sample'] for p in pk]);assert tuple(batch['images'].shape)==(32,1,3,240,320) and tuple(batch['actions'].shape)==(32,50,6) and tuple(batch['history_state'].shape)==(32,4,6);batch['images']=batch['images'].float().div_(255)
        info=[{**{k:v for k,v in p.items() if k not in ('sample','accounting','last')},**stats,'ordinal':self.cursor+j} for j,p in enumerate(pk)]; ac=[p['accounting'] for p in pk]; lasts=[p['last'] for p in pk]; combined={k:sum((v[k] for v in ac),[]) if k=='recording_ids' else sum(v[k] for v in ac) for k in ac[0]};return batch,lasts[-1],combined,info[-1],info,lasts
    def committed(self,n):
        with self.cv:
            if n!=32 or self.staged is None:raise RuntimeError('nothing to commit')
            ledger=self.q.commit(self.staged);self.cursor=ledger['cursor'];self.checkpoint_plan=dict(version=VERSION,epoch=self.ep,pass_start=self.start,cursor=self.cursor,ledger=ledger);self.staged=None;self.cv.notify_all();return self.cursor
    def close(self):
        with self.cv:self.quit=True;self.cv.notify_all()
        self.thread.join(timeout=20);self.pool.close();assert not self.thread.is_alive()
