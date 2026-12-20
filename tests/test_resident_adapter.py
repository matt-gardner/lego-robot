"""CPU-only adapter verification. Never creates a renderer, model trainer, or data authorization."""
import time
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from so101.control_model import resident_loader as rl
from so101.control_model.resident_quota import TASKS
from so101.train_entity_sim import save_training_state


class Sparse:
    def __init__(self,*args):
        self.rows={i:(str(i),'rec'+str(i),f'pile{i//4}',TASKS[i%4],i*50) for i in range(80)}
    def select(self,epoch):
        return {f'pile{k}':list(range(k*4,k*4+4)) for k in range(20)},dict(selected_starts=80)
    def intervals(self,i):return set(range(i*50,i*50+50))

class Pool:
    def __init__(self,nslots,catalog):assert nslots==4
    def poll_ready(self,slot):return True
    def close(self):pass

class Bridge:
    def __init__(self,ds,pool):self.jobs={}
    def submit(self,slot,seq,i,p,seed):assert slot not in self.jobs;self.jobs[slot]=(seq,i,p)
    def receive(self,slot,timeout):
        seq,i,p=self.jobs.pop(slot);return dict(ordinal=seq,index=i,pile_id=p,sample=dict(images=torch.zeros((1,3,240,320),dtype=torch.uint8),actions=torch.zeros(50,6),history_state=torch.zeros(4,6)),last={'tick':i},accounting={'samples':1},telemetry={'binding':'build'})


def test_atomic_restore_with_finished_but_unconsumed(tmp_path,monkeypatch):
    monkeypatch.setattr(rl,'SparsePass',Sparse); monkeypatch.setattr(rl,'DenseRenderPool',Pool);monkeypatch.setattr(rl,'DatasetBridge',Bridge)
    original=rl.start_point
    monkeypatch.setattr(rl,'start_point',lambda log,s,c: (2,c,None) if not log['steps'] else original(log,s,c))
    schedule=SimpleNamespace(identity={'index_binding_sha256':'test-only'},seed=1); log={'steps':[],'sparse_phase_start_cursor':0,'ready_shuffle_contract':rl.VERSION}
    def make(c,l):return rl.ResidentLoader(schedule,c,None,tmp_path,l)
    a=make(0,log)
    try:
        _,_,_,_,packets,_=a.get_batch(32); ids={p['index'] for p in packets};cursor=a.committed(32);log['steps'].append(dict(ordinal_start=0,next_ordinal=cursor,pile_windows=packets));log['ready_checkpoint_plan']=a.checkpoint_plan
        # Same native atomic state serializer, CPU-only objects, no optimizer updates.
        model=torch.nn.Linear(1,1);optimizer=torch.optim.AdamW(model.parameters());save_training_state(tmp_path/'state.pt',model,optimizer,1,np.random.default_rng(42),log)
        until=time.monotonic()+3
        with a.cv:
            assert a.cv.wait_for(lambda:len(a.ready)>=4,timeout=max(0,until-time.monotonic()))
            assert a.checkpoint_plan['ledger']['cursor']==32 and a.peak<=a.limit and a.packet_bytes>0
    finally:a.close()
    snap=torch.load(tmp_path/'state.pt',map_location='cpu',weights_only=False);assert {'rng','optimizer','model','log'}<=snap.keys();log=snap['log'];b=make(32,log)
    try:
        _,_,_,_,p2,_=b.get_batch(32);assert not ids&{p['index'] for p in p2};assert [p['ordinal'] for p in p2]==list(range(32,64));assert b.committed(32)==64;assert b.peak<=b.limit
    finally:b.close()


def test_legacy_partial_pass_rejected(monkeypatch):
    batch={t:list(range(k*8,k*8+8)) for k,t in enumerate(TASKS)};second={t:[i+32 for i in v] for t,v in batch.items()};monkeypatch.setattr(rl,'balanced',lambda s,e:([batch,second],{}));windows=[dict(index=i,ordinal=i,sparse_pass=9,sampler=rl.OLD) for i in range(32)];row=dict(pile_windows=windows,ordinal_start=0,next_ordinal=32);log=dict(steps=[row],ready_shuffle_contract=rl.OLD)
    with pytest.raises(ValueError,match='not fully committed'):rl.start_point(log,None,32)
    log['steps'].append(dict(ordinal_start=32,next_ordinal=64,pile_windows=[dict(index=i,ordinal=i,sparse_pass=9,sampler=rl.OLD) for i in range(32,64)]));assert rl.start_point(log,None,64)==(10,64,None)
