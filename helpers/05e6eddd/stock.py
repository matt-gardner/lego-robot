import json,glob,collections
L='/mnt/data/lego-planner-takeover/loop/'; played={json.loads(l).get('start','') for l in open(L+'plays/attempts.jsonl')}; C=collections.Counter()
for f in sorted(glob.glob(L+'tasks/far-*.json')+glob.glob(L+'tasks/places-*.json')):
    d=json.load(open(f)); R=d if isinstance(d,list) else d.get('starts') or d.get('tasks') or []
    for r in R:
        n=r.get('start') or r.get('name') or r.get('id') or ''
        if not any(p.startswith(n) for p in played) : C[r.get('far','ordinary')]+=1
print(C)
