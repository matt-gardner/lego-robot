"""Read-only rollup of coordinator's /status Command successes population. No synthetic baseline or publication."""
import argparse,hashlib,json,os
from pathlib import Path
from datetime import datetime,timezone

ROOT=Path('/mnt/dockyard/lego-robot-data/outputs'); K=('view','grasp','place','push')
now=lambda:datetime.now(timezone.utc).isoformat(); zero=lambda:dict.fromkeys(K,0)

def snapshot():
    out=dict(read_started=now(),counts=zero(),sources={},included={},policy='status behavior_success; no original-only, private acquisitions, supplemental or controlled-regrade additions')
    def read(p):
        with p.open('rb') as f: data=f.read(); mt=os.fstat(f.fileno()).st_mtime_ns
        x=json.loads(data);out['sources'][str(p.relative_to(ROOT))]=dict(mtime_ns=mt,sha256=hashlib.sha256(data).hexdigest(),updated=x.get('updated'));return x
    def add(key,cmd):out['included'].setdefault(cmd,[]).append(key);out['counts'][cmd]+=1
    files=sorted((ROOT/'side1723').glob('*/*.outcome.json')); assert files
    for p in files:
        x=read(p); name=p.name.removesuffix('.outcome.json');place='place' in str(x.get('command','')).lower() or (p.parent/(name+'.goal_audit.json')).exists()
        good=x.get('placed' if place else 'grasp_pass') is True
        if p.parent.name=='s1727' and name=='base82_grasp' and not place:good=good and read(p.parent/'endpoint_support_audit.json')['held_off_support'] is True
        if good:add(str(p.relative_to(ROOT)), 'place' if place else 'grasp')
    dense=ROOT/'dense-four-s1750';summary=read(dense/'SUMMARY.json')
    for cmd,r in summary['commands'].items():add(str((dense/r['recording']).relative_to(ROOT)),cmd.lower())
    p=dense/'clean-push-followup/p78/push.goal_audit.json'
    if read(p)['within_existing_goal_gate']:add(str(p.relative_to(ROOT)),'push')
    for group in [*(f'overnight-20261218/{s}' for s in 'BCDEFG'),'day-20261218/H','day-20261218/I','day-20261218/I/continuous-001','day-20261218/H-continuous-001']:
        p=ROOT/group/'progress.json'
        if group=='overnight-20261218/B' and not p.exists():continue
        x=read(p); counts={k:x['by_command' if group=='overnight-20261218/D' else 'counts'][k]['behavior_success'] for k in K}; assert all(type(v) is int and v>=0 for v in counts.values()); entry=out['sources'][group+'/progress.json'];entry['counts']=counts
        for k in K:out['counts'][k]+=counts[k]
        rows=x.get('rows',x.get('attempt_manifests',x.get('attempts',[]))); entry['confirmed_ids']=[r.get('id',r.get('attempt_id',r.get('manifest'))) for r in rows if isinstance(r,dict) and r.get('behavior_success') is True];entry['listed_attempt_refs']=[r for r in rows if isinstance(r,str)]
    out['read_finished']=now();return out

def at_parity():
    s=snapshot();c=s['counts'];stop=c['place']>=max(c[k] for k in ('view','grasp','push')); print('PLACE-only live cumulative behavior',c,'parity',stop,flush=True);return stop

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--receipt',type=Path);args=a.parse_args();s=snapshot();print(s['counts']);
    if args.receipt:
        with args.receipt.open('x') as f:json.dump(s,f,indent=2)
