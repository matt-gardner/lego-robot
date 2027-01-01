import json, os
s=json.load(open('short-60.json')); p=sorted({r['trajectory'].split('/')[0] for r in s})
o=os.environ['LEGO_PLANNER']+'/results/turn-data/guard-piles-short-60.json'
json.dump(dict(why='Piles of the fixed short play. No new scenes, corrections or attempts for training from them.', starts='other-commands/short-winner/STARTS.json', piles=p), open(o,'w'), indent=1); print(len(p), o, p[:3])
x=json.load(open('round5-list.json'))['scenes']; print(len(x), {k:str(v)[:150] for k,v in x[0].items()}); print('scenes on guard piles', sum(any(q in json.dumps(s) for q in p) for s in x))
