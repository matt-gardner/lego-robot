"""Fresh CPU samples only; journal IDs, not payloads. One pump exclusively owns IPC and train dataset assembly."""
import collections,hashlib,json,random,sys,threading,time,subprocess
import psutil
from pathlib import Path
import torch
from torch.utils.data import default_collate
from so101.cloud_checkpoint import atomic_json
from .pile_training_loader import DatasetBridge
from .dense_render_pool import DenseRenderPool


def deep_bytes(x,seen=None):
    seen=set() if seen is None else seen
    if id(x) in seen:return 0
    seen.add(id(x));n=sys.getsizeof(x)
    if isinstance(x,torch.Tensor):return n+x.untyped_storage().nbytes()
    if isinstance(x,dict):return n+sum(deep_bytes(k,seen)+deep_bytes(v,seen) for k,v in x.items())
    if isinstance(x,(tuple,list)):return n+sum(deep_bytes(v,seen) for v in x)
    return n


def keyed(seed,*items):return int.from_bytes(hashlib.sha256(':'.join(map(str,(seed,*items))).encode()).digest()[:8],'big')


class ReadyShuffle:
    capacity=32 # up to four ready batches, two initially targeted by producers; hard byte bound also applies
    reserve=2*1024**2
    limit=16*1024**2
    def __init__(self,schedule,cursor,ds,catalog,log,journal,lanes=4):
        self.schedule,self.cursor,self.ds,self.lanes=schedule,cursor,ds,lanes;self.journal=Path(journal);self.journal.mkdir(exist_ok=True);self.identity=schedule.identity['index_binding_sha256'];self.index_pile={i:p for p,ii in schedule.groups.items() for i in ii};self.used=collections.defaultdict(set)
        for r in log['steps']:
            for x in r.get('pile_windows',[r['pile_producer']]):
                epoch=x.get('shuffle_epoch',0);ix=x['index'];assert ix not in self.used[epoch];self.used[epoch].add(ix)
        assert sum(map(len,self.used.values()))==cursor;self.epoch=0
        while len(self.used[self.epoch])==schedule.size:self.epoch+=1
        self.ready={};self.jobs={};self.slots=[None]*4;self.byte_count=0;self.peak=0;self.sequence=0;self.produced=0;self.started=time.monotonic();self.cv=threading.Condition();self.error=None;self.closing=False;self.batch=None;self.bootstrap=True;self.last_consumed={};self.pending=collections.deque();self.expected={};self.replay_end=cursor
        while (path:=self.journal/f'{self.replay_end}.json').exists():
            v=json.loads(path.read_text());assert v['identity']==self.identity and v['cursor']==self.replay_end and len(v['selected'])==8
            picks=[tuple(x) for x in v['selected']];assert all(ix not in self.used[e] for e,ix in picks);self.expected[self.replay_end]=picks
            for e,ix in picks:self.used[e].add(ix)
            self.replay_end+=8
        snap=log.get('ready_checkpoint_plan')
        if snap:
            assert snap['cursor']==cursor and snap['identity']==self.identity;self.epoch=snap['epoch'];groups=collections.OrderedDict()
            for e,ix in snap['ready_and_inflight']:
                if ix not in self.used[e]:groups.setdefault((e,self.index_pile[ix]),[]).append(ix)
            for e,p,ids in snap['unfinished_piles']:
                groups.setdefault((e,p),[]).extend(ix for ix in ids if ix not in self.used[e])
            for (e,p),ids in groups.items():
                assert len(ids)==len(set(ids)) and all(self.index_pile[i]==p for i in ids)
                if ids:self.pending.append((e,p,collections.deque(ids)))
        else:self._plan()
        self.pool=DenseRenderPool(nslots=lanes,catalog=Path(catalog)/'collection.json');self.bridge=DatasetBridge(ds,self.pool);self.bridge.queue_uint8=True;self.thread=threading.Thread(target=self._pump,daemon=True,name='ready-pile-shuffle');self.thread.start()
    def _plan(self):
        piles=sorted(self.schedule.groups);random.Random(keyed(self.schedule.seed,'piles',self.epoch)).shuffle(piles)
        for p in piles:
            ids=[i for i in self.schedule.groups[p] if i not in self.used[self.epoch]]
            def order(i):
                ei,f=self.ds.samples[i];src,ep,rows=self.ds.episodes[ei];return ep['recording_sha256'],str(src),rows[f]['source_frame']
            if ids:self.pending.append((self.epoch,p,collections.deque(sorted(ids,key=order))))
    def _pump(self):
        try:
            while True:
                progress=False
                with self.cv:
                    if self.closing:return
                    replay=self.cursor<self.replay_end
                    if replay:wanted=self.expected[self.cursor]
                    else:
                        if not self.pending and not any(self.slots) and not self.jobs:self.epoch+=1;self._plan()
                        for s in range(4):
                            if self.slots[s] is None and self.pending:self.slots[s]=self.pending.popleft()
                    for lane in range(self.lanes):
                        if lane in self.jobs or self.byte_count+(len(self.jobs)+1)*self.reserve>self.limit or len(self.ready)+len(self.jobs)>=self.capacity:continue
                        s=lane%4
                        if replay:
                            todo=[k for k in wanted if k not in self.ready and all(j[0]!=k for j in self.jobs.values())];
                            if not todo:continue
                            e,ix=todo[0];p=self.index_pile[ix]
                        else:
                            if not self.slots[s]:continue
                            e,p,ids=self.slots[s];contrib=sum(v['pile_id']==p for v,_ in self.ready.values())+sum(j[2]==p for j in self.jobs.values())
                            if not ids or contrib>=8:continue
                            ix=ids.popleft()
                        key=e,ix;seed=keyed(self.schedule.seed,'role',e,ix)&0xffffffff;o=self.sequence;self.sequence+=1;stamp=time.monotonic();self.bridge.submit(lane,o,ix,p,seed);self.jobs[lane]=(key,s,p,stamp,seed,replay);progress=True
                for lane,(key,s,p,stamp,seed,replaying) in list(self.jobs.items()):
                    if time.monotonic()-stamp>300:raise TimeoutError(f'render lane {lane}: {key}')
                    if not self.pool.poll_ready(lane):continue
                    r=self.bridge.receive(lane,timeout=5);now=time.monotonic();r.update(shuffle_epoch=key[0],slot=s,execution_lane=lane,enqueued_monotonic=stamp,ready_monotonic=now,producer_token=r['ordinal'],worker_seed=seed);assert r['index']==key[1] and r['sample']['images'].dtype==torch.uint8;nbytes=deep_bytes(r);assert nbytes<=self.reserve
                    with self.cv:
                        self.ready[key]=(r,nbytes);del self.jobs[lane];self.byte_count+=nbytes;self.produced+=1;self.peak=max(self.peak,self.byte_count+len(self.jobs)*self.reserve);assert self.peak<=self.limit
                        if not replaying and self.slots[s] and not self.slots[s][2] and all(j[1]!=s for j in self.jobs.values()):self.slots[s]=None
                        self.cv.notify_all()
                    progress=True
                if not progress:
                    with self.cv:self.cv.wait(.005)
        except BaseException as exc:
            with self.cv:self.error=exc;self.cv.notify_all()
    def get_batch(self,n):
        assert n==8 and self.batch is None;begin=time.monotonic();rng=random.Random(keyed(self.schedule.seed,'batch',self.cursor));fixed=self.expected.get(self.cursor)
        with self.cv:
            def available():
                if fixed:return all(k in self.ready for k in fixed)
                active=len({v[0]['pile_id'] for v in self.ready.values()});return len(self.ready)>=n and (not self.bootstrap or active>=2 or (not self.pending and sum(x is not None for x in self.slots)<2))
            occupancy_at_request=len(self.ready);self.cv.wait_for(lambda:self.error or available());
            if self.error:raise RuntimeError('ready shuffle producer failed') from self.error
            self.bootstrap=False;pool=sorted(self.ready);chosen=[];piles=set();tasks=set()
            if fixed:chosen=fixed
            else:
                for _ in range(n):
                    # Random across ready examples; preferentially cover different ready piles/tasks, then uniform within the remaining ready population.
                    diverse=[k for k in pool if self.index_pile[k[1]] not in piles];novel=[k for k in diverse if self.ready[k][0]['sample']['task'] not in tasks];k=rng.choice(novel or diverse or pool);chosen.append(k);pool.remove(k);piles.add(self.index_pile[k[1]]);tasks.add(self.ready[k][0]['sample']['task'])
                atomic_json(self.journal/f'{self.cursor}.json',dict(identity=self.identity,cursor=self.cursor,selected=chosen,selection_seed=keyed(self.schedule.seed,'batch',self.cursor),ready_ids=sorted(self.ready),inflight_ids=[j[0] for j in self.jobs.values()]))
            now=time.monotonic();stats=dict(request_monotonic=begin,dequeue_monotonic=now,queue_wait_s=now-begin,ready_count_on_request=occupancy_at_request,ready_count_before_dequeue=len(self.ready),ready_bytes=self.byte_count,reserved_bytes=len(self.jobs)*self.reserve,inflight=len(self.jobs),capacity_bytes=self.limit,peak_accounted_bytes=self.peak,produced=self.produced,producer_elapsed=now-self.started,execution_lanes=self.lanes)
            packets=[]
            for k in chosen:
                r,b=self.ready.pop(k);self.byte_count-=b;packets.append(r)
            self.batch=chosen;self.cv.notify_all()
            # Keep replay barrier at current batch until committed; avoid re-producing popped keys.
            if fixed:self.expected[self.cursor]=[]
        stats.update(available_bytes=psutil.virtual_memory().available,pressure_level=int(subprocess.check_output(['/usr/sbin/sysctl','-n','kern.memorystatus_vm_pressure_level'])),draw_things_observed=any('draw-things' in (v.info['name'] or '').lower() or 'draw things' in (v.info['name'] or '').lower() for v in psutil.process_iter(['name'])))
        samples=[r['sample'] for r in packets];batch=default_collate(samples);assert batch['images'].dtype==torch.uint8;batch['images']=batch['images'].float().div_(255);assert list(batch['images'].shape)==[8,1,3,240,320];info=[{**{k:v for k,v in r.items() if k not in ('sample','last','accounting')},**stats,'ordinal':self.cursor+i} for i,r in enumerate(packets)];last=[r['last'] for r in packets];ac=[r['accounting'] for r in packets];counts={k:sum((v[k] for v in ac),[]) if k=='recording_ids' else sum(v[k] for v in ac) for k in ac[0]};return batch,last[-1],counts,info[-1],info,last
    def committed(self,n):
        with self.cv:
            assert self.batch and len(self.batch)==n;self.batch=None;self.cursor+=n;self.checkpoint_plan=dict(identity=self.identity,cursor=self.cursor,epoch=self.epoch,ready_and_inflight=[*sorted(self.ready),*(j[0] for j in self.jobs.values())],unfinished_piles=[(e,p,list(ids)) for e,p,ids in [*(v for v in self.slots if v),*self.pending]]);self.cv.notify_all();return self.cursor
    def close(self):
        with self.cv:self.closing=True;self.cv.notify_all()
        self.thread.join(timeout=20);self.pool.close();assert not self.thread.is_alive()
