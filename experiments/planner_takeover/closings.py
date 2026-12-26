import json,sys,numpy as np
from pathlib import Path
from collections import defaultdict,Counter
from planner_takeover import read_attempts
E=Path('/mnt/data/lego-planner-takeover'); R=[r for r in json.load(open(E/'work/place-error.json')) if 'looks' in r]
A={(f.name,a['name']):a for f in [E/n for n in {r['group'] for r in R}] for a in read_attempts(f)}
def grp(r): return ('B' if 'test-b' in r['group'] else 'r4' if 'r4' in r['group'] else '670')+(' rest' if 'whole' in r['kind'] else ' late')+(' 106' if 'EVAL' in r['group'] else ' train')
G=defaultdict(list)
for r in R: G[grp(r)].append(r)
q=lambda v:np.percentile(v,[25,50,75]).round(1).tolist() if len(v) else None
def rho(x,y):
    a,b=(np.argsort(np.argsort(v)) for v in (x,y)); return np.corrcoef(a,b)[0,1]
for g,S in G.items():
    if g.startswith('r4'): continue
    print('==',g,len(S))
    t=defaultdict(list); X=[]
    n=defaultdict(Counter)
    for r in S:
        f=next((l['s'] for l in r['looks'] if np.linalg.norm([l['along'],l['across'],l['high']])<15),None); s=r['at_shut']
        if f is not None and r['shut_s'] is not None: t[r['success']].append(r['shut_s']-f)
        if f is not None and s: X.append((r['shut_s']-f,np.linalg.norm([s['along'],s['across'],s['high']]),abs(s['turn'])))
        with np.load(A[r['group'],r['name']]['motion']) as m: o=m['requested_joint_targets_rad'][:,5]
        first=int(round(0)); below=o<-.1; ev=0; up=True
        for v in o[::17]:
            if v<-.1 and up: ev+=1; up=False
            elif v>.02: up=True
        n[r['success']][min(ev,5)]+=1
    print('  told to shut, s after first within 15 mm: failures',q(t[False]),'successes',q(t[True]),'; rank correlation of that time with distance then',round(rho(*np.array(X).T[:2]),2))
    print('  closings an attempt: failures',dict(sorted(n[False].items())),'successes',dict(sorted(n[True].items())))
    good=lambda s:np.hypot(s['along'],s['across'])<4 and abs(s['high'])<4 and abs(s['turn'])<10
    C=[(good(r['at_shut']),r['success']) for r in S if r['at_shut']]; k=Counter(C)
    print('  succeeds if within 4 mm, 4 mm, 10 deg at first closing:',k[True,True],'of',k[True,True]+k[True,False],'; if not:',k[False,True],'of',k[False,True]+k[False,False])
    hs=[r['at_shut']['high'] for r in S if r['at_shut']]; print('  high at first closing, ALL attempts',q(hs),'; over +3:',sum(h>3 for h in hs),'under -3:',sum(h<-3 for h in hs),'of',len(hs))
    lag=[r['at_shut']['high']-r['at_shut']['told']['high'] for r in S if r['at_shut']]; print('  hand above its own order then',q(lag))
    lv=[(r['pile'],r['at_shut']['far'],r['at_shut']['left']) for r in S if r['at_shut']]; print('  far/left at first closing, all: mean',np.mean([x[1:] for x in lv],0).round(1),'sd',np.std([x[1:] for x in lv],0).round(1))
O=[r for r in json.load(open(E/'work/place-error.json')) if 'looks' not in r and r['at_shut']]
for n in sorted({r['group'] for r in O}): print(n,'hand above order at closing',q([r['at_shut']['high']-r['at_shut']['told']['high'] for r in O if r['group']==n]))
