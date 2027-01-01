"""Share of planned closings over 10 mm short or too far, on the held-back sets, with the range over sets. usage: held_short.py BEFORE AFTER (names of held-*.json without 'held-' and '.json')"""
import json,sys,numpy as np
S=[{(r['name'],r['frame']):r for r in json.load(open(f'held-{n}.json'))} for n in sys.argv[1:]]
K=sorted(S[0]); rng=np.random.default_rng(0)
d=np.array([S[0][k]['depth'] for k in K]); g=np.array([S[0][k]['set'] for k in K]); u=np.array([S[0][k]['ruler'] for k in K])
P=[np.array([s[k]['plan_short'] for k in K]) for s in S]
for t,m in (('80-95',(d>=80)&(d<95)),('over 95',d>=95),('over 95, ruler',(d>=95)&u),('over 95, none',(d>=95)&~u),('all',d>0)):
    e={x:np.flatnonzero(m&(g==x)) for x in set(g[m])}; L=sorted(e)
    for w,f in (('short >10',lambda p:p>10),('too far >10',lambda p:p<-10),('within 10',lambda p:abs(p)<=10)):
        a,b=f(P[0]).astype(float),f(P[1]).astype(float); q=[]
        for _ in range(1000):
            i=np.concatenate([e[x] for x in rng.choice(L,len(L))]); q.append(b[i].mean()-a[i].mean())
        print(f'{t:15} {m.sum():3} {w:12} {a[m].mean():.0%} -> {b[m].mean():.0%} (change {100*np.percentile(q,2.5):+.0f} to {100*np.percentile(q,97.5):+.0f})')
    print(f'{t:15} typical size of the miss along the ray {np.median(abs(P[0][m])):.1f} -> {np.median(abs(P[1][m])):.1f} mm')
