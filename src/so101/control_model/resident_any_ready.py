"""Best-effort task quotas on completed examples; workers stay on one pile until exhausted."""
from collections import Counter, defaultdict
import hashlib
import json
from .resident_quota import TASKS


def quotas(tasks):
    n=Counter(tasks)
    if sum(n.values())!=32 or set(n)-set(TASKS): raise ValueError('invalid physical batch')
    return {'batch_quota_misses':sum(max(0,8-n[t]) for t in TASKS),'batch_command_counts':{t:n[t] for t in TASKS},'batch_command_targets':dict.fromkeys(TASKS,8)}


class AnyReady:
    capacity=40
    def __init__(self, windows, binding, epoch, start, resume=None):
        self.windows=dict(windows);self.start=start
        if any(t not in TASKS for p,t in self.windows.values()):raise ValueError('unknown task')
        self.key=hashlib.sha256(json.dumps(['any32-v1',binding,epoch,start,sorted(self.windows.items())],separators=(',',':')).encode()).hexdigest()
        self.committed=[] if resume is None else list(resume['ids']);old=set(self.committed)
        if resume is not None and (resume['key']!=self.key or resume['cursor']!=start+len(old) or len(old)!=len(self.committed) or len(old)%32 or not old<=self.windows.keys()):raise ValueError('invalid committed pass prefix')
        self.todo=defaultdict(lambda:defaultdict(list)); self.supply=Counter()
        for i,(p,t) in sorted(self.windows.items(),reverse=True):
            if i not in old:self.todo[p][t].append(i);self.supply[t]+=1
        self.piles=[None]*4; self.pending={};self.ready={};self.tokens=0;self.peak=0;self.loads=0
    @property
    def left(self):return len(self.windows)-len(self.committed)
    def issue(self,slot):
        if slot not in range(4) or slot in self.pending:raise ValueError('invalid slot')
        occupied=len(self.pending)+len(self.ready)
        if occupied>=min(self.capacity,32*(self.left//32)):return None
        p=self.piles[slot]; need=Counter(self.windows[i][1] for i in self.ready);need.update(self.windows[i][1] for _,i in self.pending.values())
        def tasks(p):return [t for t in TASKS if p is not None and self.todo[p][t]]
        if not tasks(p):
            candidates=[q for q in self.todo if q not in self.piles and tasks(q)]
            if not candidates:return None
            def score(q):return sum(min(max(0,8-need[t]),len(self.todo[q][t]))/max(1,self.supply[t]) for t in tasks(q))
            p=max(sorted(candidates),key=score);self.piles[slot]=p;self.loads+=1
        t=min(tasks(p),key=lambda t:(need[t]>=8,need[t],self.supply[t],t));i=self.todo[p][t].pop();self.supply[t]-=1;self.tokens+=1;ticket=(self.tokens,i);self.pending[slot]=ticket;self.peak=max(self.peak,occupied+1);return ticket
    def complete(self,slot,ticket):
        if self.pending.get(slot)!=ticket:raise ValueError('stale or foreign completion')
        del self.pending[slot];self.ready[ticket[1]]=None
    def batch(self):
        if len(self.ready)<32:return None
        picked=[];extra=[];counts=Counter()
        for i in self.ready:
            t=self.windows[i][1]
            if counts[t]<8:picked.append(i);counts[t]+=1
            else:extra.append(i)
        return picked+extra[:32-len(picked)]
    def commit(self,ids):
        if ids is None or ids!=self.batch():raise ValueError('stale or incomplete selection')
        for i in ids:del self.ready[i]
        self.committed.extend(ids);return self.ledger()
    def ledger(self):return {'key':self.key,'cursor':self.start+len(self.committed),'ids':self.committed.copy()}
