"""Deterministic train-only four-pile schedule. No render, device, timing or worker state enters the order."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from functools import lru_cache
import numpy as np


def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Draw:
    ordinal:int
    slot:int
    pile_id:str
    index:int
    seed:int


class WindowSchedule:
    def __init__(self, dataset, catalog, seed):
        self.seed=seed; self.groups=defaultdict(list); binding=[]; train=set(catalog['train_segments']);held=set(catalog['validation_segments']); commands=defaultdict(set)
        for ix,(ei,offset) in enumerate(dataset.samples):
            path,ep,rows=dataset.episodes[ei];r=catalog['recordings'][ep['recording_id']];p=r['pile_sha256'];assert str(path) in train-held and ep['split']=='train' and r['recording_sha256']==ep['recording_sha256'];self.groups[p].append(ix);commands[p].add(ep['task']);binding.append((p,ep['recording_sha256'],rows[offset]['source_frame'],str(path),offset))
        self.size=len(binding);assert self.size and len(self.groups)>=4
        self.identity=dict(version='pile-window-v1',seed=seed,slots=4,index_binding_sha256=digest(binding),windows=self.size,piles=len(self.groups),multitask_piles=sum(len(ts)>1 for ts in commands.values()))

    @lru_cache(maxsize=2)
    def epoch(self, number):
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,number]));piles=[str(x) for x in rng.permutation(sorted(self.groups))];slots=[None]*4;out=[]
        def replace(s):
            if piles:
                p=piles.pop();slots[s]=(p,rng.permutation(self.groups[p]).tolist())
            else:slots[s]=None
        for s in range(4):replace(s)
        while any(slots):
            counts=[len(x[1]) if x else 0 for x in slots];s=int(np.searchsorted(np.cumsum(counts),rng.integers(sum(counts)),side='right'));p,remaining=slots[s];out.append((s,p,remaining.pop()));
            if not remaining:replace(s)
        assert len(out)==self.size;return tuple(out)

    def draw(self,ordinal):
        if ordinal<0:raise ValueError('negative schedule cursor')
        epoch,k=divmod(ordinal,self.size);slot,p,ix=self.epoch(epoch)[k];seed=int.from_bytes(hashlib.sha256(f'pile-window-v1:{self.seed}:{ordinal}'.encode()).digest()[:4],'big');return Draw(ordinal,slot,p,ix,seed)


class OrderedRequests:
    """Up to one request per slot in a bounded ordinal lookahead; only next() removes a receipt."""
    def __init__(self,schedule,pool,cursor,parallel,lookahead=8):
        self.schedule=schedule; self.pool=pool; self.cursor=cursor; self.parallel=parallel;self.lookahead=lookahead;self.outstanding={}

    def fill(self):
        for o in range(self.cursor,self.cursor+(self.lookahead if self.parallel else 1)):
            d=self.schedule.draw(o)
            if d.slot in self.outstanding:continue
            self.pool.submit(d.slot,d.ordinal,d.index,d.pile_id,d.seed);self.outstanding[d.slot]=d

    def next(self):
        import time
        t=time.monotonic();self.fill();d=self.schedule.draw(self.cursor);assert self.outstanding[d.slot]==d
        r=self.pool.receive(d.slot,timeout=240);assert (r['ordinal'],r['slot'],r['index'],r['pile_id'])==(d.ordinal,d.slot,d.index,d.pile_id)
        del self.outstanding[d.slot];self.cursor+=1
        if self.parallel:self.fill()
        return r,time.monotonic()-t
