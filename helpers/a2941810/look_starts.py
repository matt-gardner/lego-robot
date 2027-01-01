import json, os
from collections import Counter
P=os.environ['LEGO_PLANNER']+'/other-commands/dagger-4/'
r=json.load(open(P+'STARTS.json')); k=json.load(open('servers/sft-heaps-11/starts.json'))
print(len(r), {a:(v if len(str(v))<120 else str(v)[:120]) for a,v in r[0].items()})
print('ready', Counter((s['command'],s.get('test_kind'),s.get('kind')) for s in r if k.get(s['name'])=='ready'))
print('piles', len({s.get('pile') for s in r if k.get(s['name'])=='ready'}))
p=P+'attempts/attempts.jsonl'
a=[json.loads(l) for l in open(p)]; print(len(a), Counter((x['command'],x['test_kind'],x['success']) for x in a))
