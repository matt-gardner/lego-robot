"""Checkpoint-boundary rolling sparse tape loader. Never edits the live signed-v3 job.

A checkpoint pairs optimizer state with checkpoint() output from the *same* commit.
On recovery regenerate all undurable payloads, never infer consumption from issue,
enqueue, file mtime, or a separately written cursor. Pass tail waits for additions.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import threading
from so101.sft_view import SftView, canonical_digest, current
from .sparse_windows import WindowIntervals


def require(v, why):
    if not v:raise ValueError(why)


digest = canonical_digest


class Snapshot:
    """Every eligible window of one SFT view, keyed by source recording and first frame."""
    def __init__(self,store,*,revision=None):
        self.store=Path(store);self.revision=current(self.store) if revision is None else revision
        require(len(self.revision)==64 and all(c in '0123456789abcdef' for c in self.revision),'invalid revision')
        self.root=self.store/'revisions'/self.revision;self.view=SftView(self.root);self.pin={'revision':self.revision}
        report=self.view.report;self.norm=canonical_digest(report['normalization']);self.held=canonical_digest([self.view.held_digest,report['reserved_entries']]);self.data={};self.segments={};windows={};index=0
        for key in report['train_segments']:
            md,rows=self.segments[key]=self.view.segment(key);spec=report['segments'][key]
            for offset in spec['offsets']:
                k=md['recording_sha256']+':'+str(rows[offset]['source_frame']);require(k not in self.data,'duplicate canonical window ID')
                self.data[k]=(report['recordings'][md['recording_id']]['pile_sha256'],md['task'],key,offset,index);windows[k]=(spec['trajectory'],rows[offset]['source_frame']);index+=1
        self.windows=WindowIntervals(self.view,windows)

    def intervals(self,k):return self.windows.intervals(k)

    def payload(self,k):
        pile,task,src,f,_=self.data[k];md,rows=self.segments[src];return dict(window_id=k,pile=pile,task=task,source=src,offset=f,recording=md['recording_id'],history=rows[f-3:f+1],trajectory=rows[f:f+51])


def adopt(checkpoint,snapshot):
    """Carry sampler progress from the revision a view replaced. Window IDs name source recordings, so they survive."""
    plan=dict(checkpoint);checksum=plan.pop('sha256');require(digest(plan)==checksum,'corrupt sampler checkpoint')
    if plan['pin']==snapshot.pin:return checkpoint
    require(plan['pin']['revision'] in snapshot.view.report['replaces']['revisions'],'sampler checkpoint belongs to an unrelated dataset')
    require(set(plan['expected'])|{k for _,k in plan['historical_debt']}<=snapshot.data.keys(),'view lost windows the checkpoint reserved')
    plan['pin']=snapshot.pin;return dict(**plan,sha256=digest(plan))


class RollingResident:
    """Four single-lane pile producers. `take` leases, `commit` alone advances.

    `refresh` only at an optimizer boundary; it waits for submitted jobs and
    regenerates uncommitted payloads. Pile revisits include only new obligations.
    `produce(snapshot,id)` may supply the runtime's qualified render/sample bridge;
    default returns original signed timeline/target rows, not imitation tensors.
    """
    def __init__(self,snapshot,checkpoint=None,*,capacity=40,produce=None):
        require(capacity>=32,'queue cannot hold a physical batch');self.snap=snapshot;self.capacity=capacity;self.produce=produce or (lambda s,k:s.payload(k));self.executors=[ThreadPoolExecutor(1,thread_name_prefix=f'pile-{s}') for s in range(4)];self.jobs={};self.ready={};self.leases=[None]*4;self.staged=None;self.drains=[];self.debt=[];self.repaid=[];self.carried=[];self.previous_round=None;self.last_step=0;self.epoch=0;self.expected=[];self.used=[];self.universe={};self.closed=False
        if checkpoint:
            cp=dict(checkpoint);checksum=cp.pop('sha256');require(digest(cp)==checksum and cp['version']==1 and snapshot.pin==cp['pin'],'checkpoint/revision mismatch');self.epoch=cp['epoch'];self.last_step=cp['step'];self.expected=list(cp['expected']);self.used=list(cp['committed']);self.drains=list(cp['drains']);self.debt=list(cp.get('historical_debt',[]));self.repaid=list(cp.get('repaid',[]));self.carried=list(cp.get('carried',[]));self.previous_round=cp.get('previous_round');require(len(set(self.expected))==len(self.expected) and len(set(self.used))==len(self.used) and set(self.used)<=set(self.expected),'invalid checkpoint membership')
        self.extend(snapshot)
        if checkpoint:self.restore_leases(checkpoint.get('active_leases',[]))

    def restore_leases(self,owners):
        """Regenerate undurable payloads, but never rotate a partially drained lane."""
        seen=set()
        for item in owners:
            slot,p=item['slot'],item['pile'];require(slot in range(4) and p not in seen and self.leases[slot] is None,'conflicting recovery leases');seen.add(p)
            if self.todo[p]:self.leases[slot]=(p,list(self.todo[p]),[])

    @staticmethod
    def identity(s,k):
        p,t,src,f,_=s.data[k];return p,t,src,f

    def extend(self,s):
        require(self.staged is None and not self.jobs,'cannot refresh with unsettled optimizer/render transactions');require(self.snap.norm==s.norm and self.snap.held==s.held,'normalization or independent cohort changed');require(all(k in s.data and self.identity(s,k)==v for k,v in self.universe.items()),'superseded or changed source identity');occupied=set()
        for k in self.expected:
            keys=s.intervals(k);require(len(keys)==50 and not occupied.intersection(keys),'new alias conflicts with checkpoint reservations');occupied.update(keys)
        # Seed with *all* old reservations (committed AND outstanding), then
        # exhaust every compatible offset, including starts preceding the phase.
        priority={k for _,k in self.debt};require(priority<=s.data.keys(),'unresolved historical window identity')
        for k in sorted(s.data,key=lambda k:(k not in priority,s.data[k][0],k.split(':')[0],(int(k.split(':')[1])-self.epoch*17)%50,int(k.split(':')[1]))):
            if k in self.universe:continue
            keys=s.intervals(k)
            if len(keys)==50 and not occupied.intersection(keys):self.expected.append(k);occupied.update(keys)
        self.snap=s;self.universe={k:self.identity(s,k) for k in s.data};self.ready.clear();self.leases=[None]*4;self.todo=defaultdict(list);used=set(self.used)
        for k in self.expected:
            if k not in used:self.todo[s.data[k][0]].append(k)

    def _fill(self):
        busy=set(self.jobs)
        for slot in range(4):
            if slot in busy or len(self.ready)+len(self.jobs)>=self.capacity:continue
            lease=self.leases[slot]
            if lease is None:
                owned={v[0] for v in self.leases if v};p=next((x for x in sorted(self.todo) if self.todo[x] and x not in owned),None)
                if p is None:continue
                lease=self.leases[slot]=(p,list(self.todo[p]),[])
            p,ids,acked=lease;k=self.todo[p].pop(0);self.jobs[slot]=(k,self.executors[slot].submit(self.produce,self.snap,k))

    def _collect(self,block):
        if block and self.jobs:wait([v[1] for v in self.jobs.values()],return_when=FIRST_COMPLETED)
        for slot,(k,future) in list(self.jobs.items()):
            if not future.done():continue
            self.ready[k]=future.result();del self.jobs[slot];p,ids,acked=self.leases[slot];acked.append(k)
            if not self.todo[p]:
                require(ids==acked,'pile rotation before final enqueue');self.drains.append(dict(pile=p,slot=slot,revision=self.snap.pin['revision'],expected=ids,queued=acked.copy()));self.leases[slot]=None

    def take(self):
        require(self.staged is None,'uncommitted batch');
        while len(self.ready)<32:
            self._fill();self._collect(False)
            if len(self.ready)>=32:break
            if self.jobs:self._collect(True)
            elif not any(self.todo.values()):return None # durable tail, retry after refresh
        counts=Counter();chosen=[];extras=[]
        for k in self.carried:
            if k in self.ready:
                chosen.append(k);counts[self.snap.data[k][1]]+=1
        for k in self.ready:
            if k in chosen:continue
            t=self.snap.data[k][1]
            if counts[t]<8 and len(chosen)<32:chosen.append(k);counts[t]+=1
            else:extras.append(k)
        self.staged=chosen+extras[:32-len(chosen)];return [(k,self.ready[k]) for k in self.staged]

    def commit(self,step):
        require(self.staged is not None and step==self.last_step+1,'optimizer transaction mismatch');self.last_step=step;self.used.extend(self.staged)
        for k in self.staged:
            del self.ready[k]
            if k in self.carried:self.carried.remove(k)
            owed=next((x for x in self.debt if x[1]==k),None)
            if owed is not None:self.debt.remove(owed);self.repaid.append([*owed,step])
        self.staged=None;return self.checkpoint()

    def checkpoint(self):
        require(self.staged is None,'uncommitted optimizer transaction');cp=dict(version=1,pin=dict(self.snap.pin),epoch=self.epoch,step=self.last_step,expected=list(self.expected),committed=list(self.used),drains=list(self.drains),active_leases=[dict(slot=i,pile=v[0],expected=list(v[1]),queued=list(v[2])) for i,v in enumerate(self.leases) if v is not None],historical_debt=list(self.debt),repaid=list(self.repaid),carried=list(self.carried),previous_round=self.previous_round);return dict(**cp,sha256=digest(cp))

    def refresh(self,snapshot):
        require(self.staged is None,'uncommitted optimizer transaction');
        if self.snap.pin==snapshot.pin:return
        while self.jobs:self._collect(True)
        active=self.checkpoint()['active_leases'];self.extend(snapshot);self.restore_leases(active)

    def next_pass(self):
        """Explicit optimizer boundary. Preserve tail and its canonical reservations.

        Return False for a genuinely short corpus with no compatible fresh work;
        leave that round and all outstanding examples intact until source arrival.
        """
        outstanding=[k for k in self.expected if k not in set(self.used)]
        require(len(outstanding)<32 and not self.jobs and not any(self.todo.values()) and self.staged is None and set(self.ready)==set(outstanding),'not a fully enqueued pass boundary')
        prior=self.checkpoint();candidate=RollingResident.__new__(RollingResident);candidate.__dict__=dict(self.__dict__);candidate.epoch+=1;candidate.expected=list(outstanding);candidate.carried=list(outstanding);candidate.used=[];candidate.universe={};candidate.ready={};candidate.drains=[];candidate.previous_round=dict(epoch=self.epoch,step=self.last_step,checkpoint_sha256=prior['sha256'],expected=len(self.expected),committed=len(self.used),carried=list(outstanding));candidate.extend(self.snap)
        if len(candidate.expected)<32:return False
        self.__dict__.update(candidate.__dict__);return True

    def close(self):
        for pool in self.executors:pool.shutdown(wait=True,cancel_futures=True)
        self.closed=True
