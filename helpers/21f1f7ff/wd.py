import json,time
L='/mnt/data/lego-planner-takeover/loop/'
T=open('/mnt/data/lego-planner-takeover/work/matt-queue/test-piles.txt').read().split()
try: W={json.loads(l).get('trajectory') for l in open(L+'withdrawn.jsonl')}
except FileNotFoundError: W=set()
A=[json.loads(l) for l in open(L+'answered.jsonl')]; out=[a['trajectory'] for a in A if a['trajectory'].split('/')[0] in T and a['trajectory'] not in W]
with open(L+'withdrawn.jsonl','a') as f:
    for t in out: f.write(json.dumps(dict(trajectory=t,why="test pile of Matt's plays",at=time.time()))+'\n')
print(out)
