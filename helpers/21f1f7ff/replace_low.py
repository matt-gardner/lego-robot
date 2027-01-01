"""Replaces taught lessons by their lower way where that rises at least 5 mm less: hands the lower one over, then withdraws the old one. usage: replace_low.py [--do]"""
import json,sys,time,types,collections,statistics
import loop_worker as W
from pathlib import Path
W.begin(); R=W.lines(Path('/tmp/planner/lower/taught.jsonl')); gain=lambda r:r['rise_mm']-r['tried'][-1]['went_rise_mm']
gone={r.get('trajectory') for r in W.lines(W.DATA/'loop/withdrawn.jsonl')}
A={r['trajectory']:r for r in W.lines(W.DATA/'loop/answered.jsonl')}
big=[r for r in R if r.get('lower') and gain(r)>=5 and r['trajectory'] not in gone]
place=[r for r in big if A[r['trajectory']]['command']!='grasp']; big=[r for r in big if A[r['trajectory']]['command']=='grasp']
print('places, whose lower way is only a grasp, left as they are',len(place),'| grasps',len(big),collections.Counter(A[r['trajectory']]['kind'] for r in big))
print(len(R),collections.Counter(r['why'][:50] for r in R)); print('lower at all',sum(bool(r.get('lower')) for r in R),'by 5 mm or more',len(big),'median gain',statistics.median(map(gain,big)) if big else None,'rise before/after',statistics.median(r['rise_mm'] for r in big),statistics.median(r['tried'][-1]['went_rise_mm'] for r in big))
if '--do' in sys.argv:
    D=W.Desk(types.SimpleNamespace(loop=W.DATA/'loop',work=W.DATA/'work/loop-worker',now_seed=0)); D.held(); W.MOST_A_TASK=5; c=collections.Counter()  # The old one of the same piece goes.
    D.unplayed=lambda: set()  # It only takes the place of a lesson on the same piece.
    for r in big:
        f=Path(r['lower'])
        if not f.exists(): c['gone']+=1; continue
        a=W.audited(f)
        if a['named']: c['audit: '+', '.join(a['named'])]+=1; continue
        if D.give(dict(saved=str(f),audit=a,moment='closes empty' if A[r['trajectory']]['kind']=='closes empty' else 'after an empty closing',more=dict(rises_mm=r['tried'][-1]['went_rise_mm'],instead_of=r['trajectory'])),'mass',None,None):
            with (W.DATA/'loop/withdrawn.jsonl').open('a') as file: file.write(json.dumps(dict(trajectory=r['trajectory'],why=f"a way that rises {gain(r):.0f} mm less works; taught in its stead",at=time.time()))+'\n')
            c['replaced']+=1
        else: c['desk refuses']+=1
    with (W.DATA/'work/lower-ways.jsonl').open('a') as file: file.write(''.join(json.dumps(r,default=float)+'\n' for r in R))
    print(c,dict(D.counts))
