"""How many sets the planner solves, by metres from the robot. usage: faraway.py STATES_FOLDER..."""
import json,glob,sys
from collections import Counter,defaultdict
T=defaultdict(Counter); why=defaultdict(Counter)
for d in sys.argv[1:]:
    for f in glob.glob(d+'/*.json'):
        L=defaultdict(list)
        for r in json.load(open(f))['rows']:
            if 'trace' in r: print(r['trace'][-300:])
            if 'line' in r: L[r['line']].append(r)
            else: why['no line'][r['result'][:40]]+=1
        for v in L.values():
            away=next((r['off']['away_mm'] for r in v if r.get('off')),None); k=-1 if away is None else away//20*20
            n=sum('saved' in r for r in v); T[k]['lines']+=1; T[k]['sets']+=n>=3; T[k]['answers']+=n if n>=3 else 0
            for r in v:
                if 'saved' not in r: why[k][r['result'][:40]]+=1
for k in sorted(T): print(k,dict(T[k]),dict(why[k].most_common(5)))
print(why['no line'].most_common(8))
