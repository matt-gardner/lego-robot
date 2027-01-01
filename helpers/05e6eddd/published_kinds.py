import json,collections,pathlib,sys
L=pathlib.Path('/mnt/data/lego-planner-takeover/loop'); C=collections.Counter(); S=sys.argv[1]; P=set(); n=0
for l in open(L/'answered-held.jsonl'):
    if S not in l: continue
    r=json.loads(l); d=json.load(open(L/'answered/trajectories'/r['trajectory']/'trajectory.json')); g=d['command']['goal_xy']; n+=1; P.add(r['trajectory'].split('/')[0])
    C[d['correction']['made'],'far' if (g[0]**2+g[1]**2)**.5>=.27 else 'near']+=1
print(n,'on',len(P),'piles',dict(C)); print(l[:0],r if n<1 else {k:str(v)[:60] for k,v in r.items()})
