"""Join stable, checkpointed pile leases to the real four-lane renderer and authentic entity tensors."""
import itertools
import threading
import time
from pathlib import Path
from torch.utils.data import default_collate
from .rolling_resident import Snapshot,RollingResident,require
from .rolling_native_admission import admit
from .dense_render_pool import DenseRenderPool
from .pile_training_loader import DatasetBridge
from .resident_any_ready import quotas
from .ready_shuffle import keyed,deep_bytes
from .dense_tape import read

VERSION='rolling-native-resident-v1'

class NativeRolling:
    def __init__(self,snapshot,dataset,log,make_dataset):
        self.store=snapshot.store;self.outputs=snapshot.outputs;self.make_dataset=make_dataset;self.cursor=log['pile_consumed_cursor'];self.tokens=itertools.count(1);self.lock=threading.Lock();self.pool=None;self.bind(snapshot,dataset)
        plan=log['ready_checkpoint_plan'];require(plan['step']==log['steps'][-1]['step'],'cursor/optimizer step mismatch');self.q=RollingResident(snapshot,plan,capacity=32,produce=self.produce);self.checkpoint_plan=plan
    def bind(self,s,ds):
        if self.pool:self.pool.close()
        self.indices={}
        for ix,(ei,f) in enumerate(ds.samples):
            src,e,rows=ds.episodes[ei];k=e['recording_sha256']+':'+str(rows[f]['source_frame']);p,t,seg,off,_=s.data[k];require(str(src)==seg and f==off and t==e['task'],'native dataset binding mismatch');self.indices[k]=ix
        require(len(self.indices)==len(s.data)==len(ds.samples),'native population mismatch');self.pool=DenseRenderPool(nslots=4,catalog=s.root/'collection.json');self.bridge=DatasetBridge(ds,self.pool);self.bridge.queue_uint8=True
    def produce(self,s,k):
        # Single-worker executors have a stable pile-N prefix. Only tensor assembly mutates dataset rows/provider.
        slot=int(threading.current_thread().name.split('_')[0].removeprefix('pile-'));i=self.indices[k];pile,t,src,f,_=s.data[k];seed=keyed(61000,VERSION,self.q.epoch,k)&0xffffffff;tok=next(self.tokens);st=time.monotonic();self.bridge.submit(slot,tok,i,pile,seed)
        deadline=st+360
        while not self.pool.poll_ready(slot):
            if time.monotonic()>deadline:raise TimeoutError((slot,k))
            time.sleep(.005)
        with self.lock:p=self.bridge.receive(slot,timeout=10)
        require(deep_bytes(p)<=2*1024**2,'rendered packet exceeds reservation');p.update(window_id=k,recording=s.segments[src][0]['recording_id'],source_frame_start=int(k.split(':')[1]),sparse_task=t,sparse_pass=self.q.epoch,execution_lane=slot,worker_seed=seed,sampler=VERSION,revision=s.revision,producer_token=tok,enqueued_monotonic=st,ready_monotonic=time.monotonic());return p
    def refresh(self):
        pin=read(self.store/'CURRENT.json');s=self.q.snap
        if s.pin!=pin:
            new=Snapshot(self.store,self.outputs,revision=pin);admit(new.root);self.q.refresh(new);self.bind(new,self.make_dataset(new.root))
    def get_batch(self,n):
        require(n==32,'physical batch 32 required');st=time.monotonic();self.refresh();pairs=self.q.take()
        while pairs is None:
            if not self.q.next_pass():time.sleep(5);self.refresh()
            pairs=self.q.take()
        packets=[p for k,p in pairs];ks=[k for k,p in pairs];s=self.q.snap;require(len(set.union(*(s.intervals(k) for k in ks)))==32*50,'overlapping optimizer windows');batch=default_collate([p['sample'] for p in packets]);require(tuple(batch['images'].shape)==(32,1,3,240,320) and tuple(batch['actions'].shape)==(32,50,6) and tuple(batch['history_state'].shape)==(32,4,6),'tensor shape mismatch');batch['images']=batch['images'].float().div_(255)
        stats=dict(queue_wait_s=time.monotonic()-st,execution_lanes=4,revision=s.revision,revision_receipt=s.pin['receipt'],intake=read(s.root/'summary.json'),coverage_obligations=len(self.q.expected),sampler=VERSION,**quotas(p['sparse_task'] for p in packets));info=[dict({k:v for k,v in p.items() if k not in ('sample','accounting','last')},**{'ordinal':self.cursor+j}) for j,p in enumerate(packets)];lasts=[p['last'] for p in packets];ac=[p['accounting'] for p in packets];combined={k:sum((v[k] for v in ac),[]) if k=='recording_ids' else sum(v[k] for v in ac) for k in ac[0]};return batch,lasts[-1],combined,{**info[-1],**stats},info,lasts
    def committed(self,n):
        require(n==32,'physical batch mismatch');self.checkpoint_plan=self.q.commit(self.q.last_step+1);self.cursor+=n;return self.cursor
    def close(self):
        self.q.close();self.pool.close()
