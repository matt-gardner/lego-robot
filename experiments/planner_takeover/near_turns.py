import json,sys,numpy as np
from collections import defaultdict
E='/mnt/data/lego-planner-takeover/work/'
for f in ('sets-against-r2c.json','sets-against.json'):
    rows=json.load(open(E+f)); g=defaultdict(list)
    for r in rows:
        if r['far']<50:
            g['ORDINARY' if r['set'].startswith('ord') else 'ALL CORRECTIONS'].append(r)
            if not r['set'].startswith('ord'): g[r['set']].append(r)
    print('\n#####',f,'hands within 50 mm of where they close')
    for s in sorted(g,key=lambda s:-len(g[s])):
        some=g[s]
        if len(some)<8: continue
        t=np.array([[r['turned'][k]*r['turn'] if r['turned'][k] is not None else 0 for k in (0,1)]+[r['turn']] for r in some])
        c=[r['closes_s'] for r in some]
        print(f"{s:46} {len(some):5} turn over 10 deg {np.mean(abs(t[:,2])>10):4.0%}, over 30 {np.mean(abs(t[:,2])>30):4.0%}; ordered turn RMS .5 s {np.sqrt((t[:,0]**2).mean()):5.1f}, 1 s {np.sqrt((t[:,1]**2).mean()):5.1f}, all {np.sqrt((t[:,2]**2).mean()):5.1f}; closes {np.percentile(c,[10,50,90]).round(1)}; rise>5mm {np.mean([r['rise']>5 for r in some if r['closes_s']>.2] or [0]):.0%}")
