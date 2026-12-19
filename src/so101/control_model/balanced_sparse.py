"""Four task production lanes. Before rendering, plan full balanced groups from sparse nonoverlapping native intervals."""
from collections import Counter,defaultdict,deque
from pathlib import Path
import hashlib,random,threading,time
import torch
from torch.utils.data import default_collate
from .sparse_windows import SparsePass
from .ready_shuffle import keyed,deep_bytes
from .dense_render_pool import DenseRenderPool
from .pile_training_loader import DatasetBridge
from .dense_tape import read,write
from so101.cloud_checkpoint import atomic_json

TASKS=('view','grasp','place','push')
VERSION='sparse50-maxpile-quota8-v1'

def balanced(sparse,epoch):
    groups,report=sparse.select(epoch);rng=random.Random(keyed(sparse.sc.seed,VERSION,epoch));pool={t:defaultdict(list) for t in TASKS}
    for p,ii in groups.items():
        for i in ii:pool[sparse.rows[i][3]][p].append(i)
    for group in pool.values():
        for ids in group.values():rng.shuffle(ids)
    n=min(sum(map(len,g.values())) for g in pool.values())//8
    if n==0:raise ValueError(f'No valid 8-per-task sparse update in pass {epoch}: {report["selected_by_command"]}')
    batches=[];matrices=[]
    for _ in range(n):
        parts={};matrix={}
        for t,group in pool.items():
            c=Counter();ids=[]
            for k in range(8):
                available=[p for p,v in group.items() if v];least=min(c[p] for p in available);p=rng.choice(sorted(p for p in available if c[p]==least));c[p]+=1;ids.append(group[p].pop())
            matrix[t]=dict(c);parts[t]=ids
        batches.append(parts);matrices.append(matrix)
    report.update(sampler=VERSION,balanced_examples=32*n,unused_by_task={t:sum(map(len,g.values())) for t,g in pool.items()},batches=batches,task_pile_matrices=matrices);return batches,report


class BalancedSparse:
    def __init__(self,schedule,cursor,ds,catalog,log,journal):
        self.s=SparsePass(schedule,ds,catalog);self.base=log.setdefault('sparse_phase_start_cursor',cursor);self.cursor=cursor;self.local=cursor-self.base;assert self.local%32==0;self.j=Path(journal);self.j.mkdir(exist_ok=True);self.identity=schedule.identity['index_binding_sha256']+':'+VERSION;self.pool=DenseRenderPool(nslots=4,catalog=Path(catalog)/'collection.json');self.bridge=DatasetBridge(ds,self.pool);self.bridge.queue_uint8=True
        self.cv=threading.Condition();self.err=None;self.closing=False;self.ready={};self.jobs={};self.tasks=[deque() for _ in TASKS];self.plans={};self.consuming=False;self.bytes=0;self.peak=0;self.reserve=2*1024**2;self.limit=32*1024**2;self.cap=40;self.produced=0;self.begin=time.monotonic();self.epoch=self.plan_cursor=0
        while self.plan_cursor<=self.local:self.plan()
        self.thread=threading.Thread(target=self.pump,daemon=True);self.thread.start()
    def plan(self):
        ep=self.epoch;bs,rep=balanced(self.s,ep);file=self.j/f'pass-{ep}.json'
        if file.exists():assert read(file)==rep
        else:atomic_json(file,rep)
        for b in bs:
            pos=self.plan_cursor;self.plan_cursor+=32
            if pos<self.local:continue
            self.plans[pos]=(ep,b,rep['selected_starts']);
            for lane,t in enumerate(TASKS):
                # Explicit matrix reservation prevents eight PLACE requests being displaced by faster tasks.
                for i in sorted(b[t],key=lambda i:(self.s.rows[i][2],self.s.rows[i][0],self.s.rows[i][4])):self.tasks[lane].append((pos,ep,i))
        self.epoch+=1
    def pump(self):
        try:
            while True:
                active=False
                with self.cv:
                    if self.closing:return
                    if self.plan_cursor<self.local+64:self.plan()
                    for l,q in enumerate(self.tasks):
                        if l in self.jobs or not q:continue
                        pos,e,i=q[0];nt=sum(v['execution_lane']==l for v,n in self.ready.values());
                        if nt>=9 or len(self.ready)+len(self.jobs)>=self.cap or self.bytes+(1+len(self.jobs))*self.reserve>self.limit:continue
                        q.popleft();p=self.s.rows[i][2];stamp=time.monotonic();tok=self.produced+len(self.jobs);seed=keyed(self.s.sc.seed,VERSION,e,i)&0xffffffff;self.bridge.submit(l,tok,i,p,seed);self.jobs[l]=(pos,e,i,stamp,seed);active=True
                for l,(pos,e,i,st,seed) in list(self.jobs.items()):
                    if time.monotonic()-st>360:raise TimeoutError(f'sparse lane {l} request {i}')
                    if not self.pool.poll_ready(l):continue
                    r=self.bridge.receive(l,timeout=10);now=time.monotonic();assert r['index']==i and self.s.rows[i][3]==TASKS[l] and r['sample']['images'].dtype==torch.uint8;r.update(shuffle_epoch=e,execution_lane=l,slot=l,worker_seed=seed,enqueued_monotonic=st,ready_monotonic=now,producer_token=r['ordinal'],sparse_task=TASKS[l],source_frame_start=self.s.rows[i][4],recording=self.s.rows[i][1]);n=deep_bytes(r);assert n<=self.reserve
                    with self.cv:
                        del self.jobs[l];self.ready[(pos,i)]=(r,n);self.bytes+=n;self.produced+=1;self.peak=max(self.peak,self.bytes+len(self.jobs)*self.reserve);assert self.peak<=self.limit;self.cv.notify_all()
                    active=True
                if not active:
                    with self.cv:self.cv.wait(.005)
        except BaseException as e:
            with self.cv:self.err=e;self.cv.notify_all()
    def get_batch(self,n):
        assert n==32 and not self.consuming;begin=time.monotonic()
        with self.cv:
            pos=self.local;ep,plan,den=self.plans[pos];ids=[i for t in TASKS for i in plan[t]];assert len(set(ids))==32;before=len(self.ready);self.cv.wait_for(lambda:self.err or all((pos,i) in self.ready for i in ids));
            if self.err:raise RuntimeError('sparse producer failed') from self.err
            rng=random.Random(keyed(self.s.sc.seed,VERSION,'batch',pos));rng.shuffle(ids);now=time.monotonic();stats=dict(request_monotonic=begin,dequeue_monotonic=now,queue_wait_s=now-begin,ready_count_on_request=before,ready_count_before_dequeue=len(self.ready),ready_bytes=self.bytes,reserved_bytes=len(self.jobs)*self.reserve,inflight=len(self.jobs),capacity_bytes=self.limit,peak_accounted_bytes=self.peak,produced=self.produced,producer_elapsed=now-self.begin,execution_lanes=4,sparse_pass=ep,sparse_phase_offset=pos,pass_candidate_denominator=den,sampler=VERSION);pk=[]
            for i in ids:r,size=self.ready.pop((pos,i));self.bytes-=size;pk.append(r)
            self.consuming=True;self.cv.notify_all()
        union=set();counts=Counter()
        for i in ids:
            keys=self.s.intervals(i);assert len(keys)==50 and not union&keys;union|=keys;counts[self.s.rows[i][3]]+=1
        assert counts=={t:8 for t in TASKS};batch=default_collate([r['sample'] for r in pk]);assert batch['images'].dtype==torch.uint8 and tuple(batch['images'].shape)==(32,1,3,240,320);batch['images']=batch['images'].float().div_(255)
        info=[{**{k:v for k,v in r.items() if k not in ('sample','accounting','last')},**stats,'ordinal':self.cursor+j} for j,r in enumerate(pk)];last=[r['last'] for r in pk];ac=[r['accounting'] for r in pk];combined={k:sum((v[k] for v in ac),[]) if k=='recording_ids' else sum(v[k] for v in ac) for k in ac[0]};return batch,last[-1],combined,info[-1],info,last
    def committed(self,n):
        with self.cv:
            assert self.consuming and n==32;self.consuming=False;self.plans.pop(self.local);self.cursor+=32;self.local+=32;self.checkpoint_plan=dict(identity=self.identity,cursor=self.cursor,sparse_phase_offset=self.local);self.cv.notify_all();return self.cursor
    def close(self):
        with self.cv:self.closing=True;self.cv.notify_all()
        self.thread.join(timeout=20);self.pool.close();assert not self.thread.is_alive()
