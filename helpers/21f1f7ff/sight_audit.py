import json,multiprocessing,sys
from collections import Counter,defaultdict
import loop_worker as W
def one(l):
    try:
        a=W.audited(W.Path(l['folder'])); return dict(l,named=a['named'],frames=a['frames'],audit_turn=a['turn_deg'],audit_side=a['side_mm'])
    except Exception as e: return dict(l,named=['error '+repr(e)[:100]],frames=None)
if __name__=='__main__':
    root=W.DATA/'work/sight-sets'; L=W.lines(root/'sets.jsonl'); done={r['trajectory']:r for r in W.lines(root/'audited.jsonl')} if (root/'audited.jsonl').exists() else {}
    with multiprocessing.get_context('spawn').Pool(4,W.begin,maxtasksperchild=40) as p: new=p.map(one,[l for l in L if l['trajectory'] not in done],4)
    done.update({r['trajectory']:r for r in new}); rows=[done[l['trajectory']] for l in L]
    (root/'audited.jsonl').write_text(''.join(json.dumps(r,default=float)+'\n' for r in rows))
    print(len(rows),'named',Counter(n for r in rows for n in r['named']).most_common(12)); print('by kind',Counter((r['place'],bool(r['named'])) for r in rows))
    S=defaultdict(list)
    for r in rows:
        if not r['named']: S[r['line']].append(r)
    G=[s for s in S.values() if len(s)>=3 and any(r['place']=='stands right' for r in s)]; far=[r for s in G for r in s if r['place']!='stands right']
    print('sets left',len(G),'answers',sum(map(len,G)),'short ones at 90-130 mm to the grasp',sum(r['camera_mm']>=90 for r in far),'of',len(far),'piles',len({r['trajectory'].split('/')[0] for s in G for r in s}),'moving sets',sum(any(r['moving'] for r in s) for s in G),'turned',sum(any(r['turned_deg'] for r in s) for s in G))
    (root/'good-sets.jsonl').write_text(''.join(json.dumps(r,default=float)+'\n' for s in G for r in s))
