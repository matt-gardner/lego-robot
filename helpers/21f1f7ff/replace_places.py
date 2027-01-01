"""Puts place lessons in the stead of (a) grasps that were made from place plays and (b) taught places with a way at least 5 mm lower. usage: replace_places.py [--do]"""
import json,sys,time,types,collections
import loop_worker as W
from pathlib import Path
W.begin(); J=json.load(open('/tmp/planner/lower/places.json')); R={r['trajectory']:r for r in W.lines(Path('/tmp/planner/lower/places.jsonl'))}
gone={r.get('trajectory') for r in W.lines(W.DATA/'loop/withdrawn.jsonl')}; A={r['trajectory']:r for r in W.lines(W.DATA/'loop/answered.jsonl')}; c=collections.Counter(); todo=[]
for what,pairs in J.items():
    for f,old in pairs:
        r=R.get('/'.join(Path(f).parts[-2:]))
        if old in gone: c[what,'withdrawn already']+=1
        elif r is None: c[what,'not tested']+=1
        elif not r.get('lower'): c[what,r['why']]+=1
        elif what=='places' and r['rise_mm']-r['tried'][-1]['went_rise_mm']<5: c[what,'now lower by less than 5 mm']+=1
        else: todo.append((what,r,old)); c[what,'to exchange']+=1
print(dict(c))
if '--do' in sys.argv:
    D=W.Desk(types.SimpleNamespace(loop=W.DATA/'loop',work=W.DATA/'work/loop-worker',now_seed=0)); D.held(); W.MOST_A_TASK=9; D.unplayed=lambda: set(); d=collections.Counter()
    for what,r,old in todo:
        f=Path(r['lower'])
        if not f.exists(): d['gone']+=1; continue
        a=W.audited(f)
        if a['named']: d[what,'audit: '+', '.join(a['named'])]+=1; continue
        if D.give(dict(saved=str(f),audit=a,moment=A[old]['kind'],more=dict(rises_mm=r['tried'][-1]['went_rise_mm'],instead_of=old)),'mass',None,None):
            with (W.DATA/'loop/withdrawn.jsonl').open('a') as file: file.write(json.dumps(dict(trajectory=old,why='the same way carried on to the goal is taught in its stead: it came from a place' if what=='grasps' else 'a lower way works; taught in its stead',at=time.time()))+'\n')
            d[what,'exchanged']+=1
        else: d[what,'desk refuses']+=1
    print(dict(d),dict(D.counts))
