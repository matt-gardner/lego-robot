"""Choose sparse source-time windows BEFORE rendering. Only interval IDs, never render targets, enter this index."""
from collections import defaultdict,Counter
from difflib import SequenceMatcher
import hashlib,itertools,json
from pathlib import Path
import numpy as np
from .dense_tape import read,sha,write


class SparsePass:
    version='signed-ready-native-disjoint50-v1'
    def __init__(self,schedule,ds,catalog,*,auditfile=None,local=Path):
        self.sc=schedule; self.ds=ds;self.rows={};self.segs=defaultdict(list);self.uf={};self.alias_runs=[];by_pile=defaultdict(dict);self.meta={}
        cat=read(Path(catalog)/'collection.json');auditfile=auditfile or Path(catalog).parents[1]/'entity-broad-split-audit-20261219-a/split-audit.json';assert sha(auditfile)=='d04309717e836a38d8ef9c3fc35dc9101507dddf8f6d97d0d7b1bf5755ff4c5e'
        for ix,(ei,f) in enumerate(ds.samples):
            src,e,rows=ds.episodes[ei];r=e['recording_sha256'];rid=e['recording_id'];self.meta[rid]=e;assert e['split']=='train' and str(src) in cat['train_segments'];pile=cat['recordings'][rid]['pile_sha256'];w=rows[f:f+51];a=w[0]['source_frame'];assert len(w)==51 and w[-1]['source_frame']==a+50
            self.rows[ix]=(r,rid,pile,e['task'],a);self.segs[(rid,str(src))].append(ix);by_pile[pile][r]=e
        def join(a,b):
            a=self.root(a);b=self.root(b)
            if a!=b:self.uf[max(a,b)]=min(a,b)
        for pile,entries in by_pile.items():
            if len(entries)<2:continue
            sequences={};ticks={};commonsampled=False
            for e in entries.values():
                with np.load(local(Path(e['dense_recording'])/'public/native_causal.npz')) as n:
                    if 'joint_q_rad' not in n:
                        assert n['schema'].item()=='measured-observation-joints-v1';commonsampled=True
            for r,e in entries.items():
                raw=Path(e['dense_recording']);assert sha(local(raw/'episode.npz'))==r
                with np.load(local(raw/'episode.npz')) as z,np.load(local(raw/'public/native_causal.npz')) as n:
                    tick=np.rint(z['t']/.002).astype(int);cmd=z['cmd'];ap=n['previous_applied_joint_setpoints_rad'];q=z['q'] if commonsampled else n['joint_q_rad'];bodies=z['bodies'];links=z['links'];assert np.array_equal(n['obs_to_tick'],tick)
                    sig=[]
                    for i,(l,h) in enumerate(zip(tick,tick[1:])):
                        hh=hashlib.sha256()
                        for arr in (bodies[i:i+2],links[i:i+2],q[i:i+2] if commonsampled else q[l:h+1],ap[l+1:h+1],cmd[l:h]):hh.update(np.ascontiguousarray(arr).tobytes())
                        sig.append(hh.digest())
                    sequences[r]=sig;ticks[r]=tick
            for a,b in itertools.combinations(sorted(entries),2):
                for i,j,n in SequenceMatcher(None,sequences[a],sequences[b],autojunk=False).get_matching_blocks():
                    if n>=50:
                        for k in range(n):join((a,i+k),(b,j+k))
                        self.alias_runs.append([a,i,b,j,n])
            for x in read(auditfile)['prefix_audit']:
                if x['child'] not in self.meta or x['parent'] not in self.meta:continue
                ce=self.meta[x['child']];cr=ce['recording_sha256'];pr=self.meta[x['parent']]['recording_sha256']
                if cr not in entries:continue
                assert pr in entries and sha(local(Path(ce['original_packet'])/'prefix_exact.json'))==x['receipt_sha256'];idx={int(t):i for i,t in enumerate(ticks[pr])}
                for i,(lo,hi) in enumerate(zip(ticks[cr],ticks[cr][1:])):
                    if hi<=x['prefix_end_tick'] and int(lo) in idx:
                        j=idx[int(lo)];assert ticks[pr][j+1]==hi;join((cr,i),(pr,j))
    def root(self,k):
        while k in self.uf:k=self.uf[k]
        return k
    def intervals(self,i):
        r,_,_,_,a=self.rows[i];return {self.root((r,j)) for j in range(a,a+50)}
    def select(self,epoch):
        occupied=set();sel=defaultdict(list);commands=Counter();recordings=Counter();rframes=defaultdict(list)
        for (rid,src),ids in sorted(self.segs.items(),key=lambda x:(self.meta[x[0][0]]['task']=='place',x[0])):
            ids=sorted(ids,key=lambda i:self.rows[i][-1]);runs=itertools.groupby(enumerate(ids),lambda pair:self.rows[pair[1]][-1]-pair[0])
            for _,items in runs:
                run=[i for _,i in items];phase=(int.from_bytes(hashlib.sha256(f'{rid}:{src}'.encode()).digest()[:4],'big')+epoch*17)%min(50,len(run));order=run[phase:];chosen=0
                def add(i):
                    r,id_,p,t,a=self.rows[i];keys=self.intervals(i)
                    if len(keys)!=50 or keys&occupied:return False
                    occupied.update(keys);sel[p].append(i);commands[t]+=1;recordings[id_]+=1;rframes[r].append(a);return True
                for i in order:
                    if add(i):chosen+=1
                if not chosen:
                    for i in run[:phase]:
                        if add(i):break
        assert all(all(b-a>=50 for a,b in zip(sorted(seq),sorted(seq)[1:])) for seq in rframes.values());total=sum(commands.values());assert len(occupied)==50*total
        return sel,dict(version=self.version,pass_number=epoch,selected_starts=total,original_eligible=len(self.rows),selected_by_command=dict(commands),selected_by_recording=dict(recordings),recordings=len(recordings),piles=len(sel),horizon_rows=50*total,canonical_intersection_rows=0,exact_duplicate_native_runs=self.alias_runs,indices_by_pile=dict(sel))
