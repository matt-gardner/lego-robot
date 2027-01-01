import sys
src=open('held_untaught.py').read().replace('Path(__file__).parent','Path(".")')
exec(compile(src,'h','exec'))
rng=np.random.default_rng(0)
miss=lambda r:abs(r['plan_short'])<=10
for t,keep in (('all',lambda k:True),('never taught',lambda k:piece[k[0]] not in taught),('taught otherwise',lambda k:piece[k[0]] in taught)):
    K=[k for k in old if keep(k) and old[k]['depth']>=95]; S=sorted({old[k]['set'] for k in K}); c=np.array([[sum(miss(m[k]) for k in K if m[k]['set']==s) for s in S] for m in (old,new)]); n=np.array([sum(old[k]['set']==s for k in K) for s in S])
    d=[(c[1][i].sum()-c[0][i].sum())/n[i].sum() for i in rng.integers(len(S),size=(2000,len(S)))]
    print('PLANNED CLOSING',t,len(K),f'{c[0].sum()/n.sum():.0%} -> {c[1].sum()/n.sum():.0%}, change {np.percentile(d,2.5):+.0%} to {np.percentile(d,97.5):+.0%}')
