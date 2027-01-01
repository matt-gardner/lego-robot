import json,sys,os,numpy as np
from concurrent.futures import ProcessPoolExecutor
import way_in as w
from pathlib import Path
from math import comb
P=Path(os.environ['LEGO_PLANNER'])/'other-commands'
if __name__=='__main__':
    got=[]
    for t in ('standard-c1','standard-loop390'):
        base=P/t/'attempts'; rows=[json.loads(l) for l in (base/'attempts.jsonl').read_text().splitlines()]
        rows=[r for r in rows if 'any' not in r['start']]
        with ProcessPoolExecutor(6) as e: got.append({(r['start'],r['attempt'].split('-')[0]) if False else r['start']:x for r,x in zip(rows,e.map(w.look,[(base,r) for r in rows]))})
    both=[k for k in got[0] if k in got[1]]
    for key,lim in (('any_mm',w.ANY),('own_mm',w.OWN)):
        a=np.array([got[0][k][key]>lim for k in both]);c=np.array([got[1][k][key]>lim for k in both]);x,y=int((a&~c).sum()),int((~a&c).sum());n=x+y
        print(key,len(both),a.sum(),'->',c.sum(),'better',x,'worse',y,'p',round(min(1,2*sum(comb(n,i) for i in range(min(x,y)+1))/2**n),3))
