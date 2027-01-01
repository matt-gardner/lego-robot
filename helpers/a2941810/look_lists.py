import json, os, glob
from collections import Counter
P=os.environ['LEGO_PLANNER']+'/other-commands/'
for f in sorted(glob.glob(P+'*/STARTS.json')):
    r=json.load(open(f)); print(f.split('/')[-2], len(r), dict(Counter((s['command'],s.get('test_kind'),s.get('kind'),s.get('use')) for s in r)))
    a=f.replace('STARTS.json','attempts/attempts.jsonl')
    if os.path.exists(a):
        c=Counter(); n=Counter()
        for x in map(json.loads,open(a)): c[x['command'],x['test_kind']]+=x['success']; n[x['command'],x['test_kind']]+=1
        print('   played', {k:f'{c[k]}/{n[k]}' for k in n})
