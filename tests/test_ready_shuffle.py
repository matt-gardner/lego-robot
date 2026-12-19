from types import SimpleNamespace
import time,json
import torch
from so101.control_model import ready_shuffle as mod


def test_bounded_ready_only_selection_and_recovery_without_future_rng_mutation(monkeypatch,tmp_path):
    n=48;gs={str(p):list(range(p*12,(p+1)*12)) for p in range(4)};sc=SimpleNamespace(identity={'index_binding_sha256':'test'},seed=61,groups=gs,size=n);ds=SimpleNamespace(samples=[(i//12,i%12) for i in range(n)],episodes=[(str(p),{'recording_sha256':str(p)},[{'source_frame':j} for j in range(12)]) for p in range(4)])
    class Pool:
        def __init__(self,nslots,catalog):self.calls={}
        def close(self):pass
        def poll_ready(self,lane):return time.monotonic()>=self.calls[lane]
    class Bridge:
        def __init__(self,ds,pool):self.pool=pool;self.jobs={}
        def submit(self,lane,o,i,p,seed):self.jobs[lane]=(o,i,p);self.pool.calls[lane]=time.monotonic()+.002*(lane+1)
        def receive(self,lane,timeout):
            o,i,p=self.jobs.pop(lane);return dict(ordinal=o,index=i,pile_id=p,sample={'images':torch.zeros(1,3,240,320,dtype=torch.uint8),'task':str(int(p)%2)},last={'tick':i},accounting={'recording_ids':[p]},telemetry={'pid':lane})
    monkeypatch.setattr(mod,'DenseRenderPool',Pool);monkeypatch.setattr(mod,'DatasetBridge',Bridge)
    log={'steps':[]};q=mod.ReadyShuffle(sc,0,ds,tmp_path,log,tmp_path/'journal',4)
    try:
        batch,_,_,_,info,_=q.get_batch(8);indices=[x['index'] for x in info];assert len(set(indices))==8 and len({x['pile_id'] for x in info})>=2;assert batch['images'].dtype==torch.float32 and q.cursor==0;assert q.peak<=q.limit
        assert json.loads((tmp_path/'journal/0.json').read_text())['selected']==[[0,i] for i in indices]
    finally:q.close()
    q=mod.ReadyShuffle(sc,0,ds,tmp_path,log,tmp_path/'journal',8)
    try:
        _,_,_,_,info,_=q.get_batch(8);assert [x['index'] for x in info]==indices;assert q.committed(8)==8
        _,_,_,_,second,_=q.get_batch(8);assert not set(indices)&{x['index'] for x in second};assert q.committed(8)==16
    finally:q.close()
