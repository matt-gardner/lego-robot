import json
L='/mnt/data/lego-planner-takeover/loop/'
A={json.loads(l)['attempt']:json.loads(l) for l in open(L+'plays/attempts.jsonl')}
for l in open(L+'answered-held.jsonl'):
    r=json.loads(l); a=A.get(r.get('from_attempt') or '')
    if a and a.get('round',0)>=32: print(r['trajectory'],r['kind'],a['attempt'],a.get('far'),[a['target'],a['goal']])
