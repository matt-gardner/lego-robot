import json,numpy as np
for n in ('standard-loop921','loop-plays'):
    R=[json.loads(l) for l in open(f'/tmp/audit/ret/letting-go-{n}.jsonl')]; go=[r for r in R if r['open_s'] is not None]
    for far in (0,1):
        g=[r for r in go if (r['goal']>=.27)==far]; f=[r for r in g if not r['success']]
        print(n,'far' if far else 'near','let go',len(g),'over 10 mm',sum(r['off']>10 for r in g),'| failed',len(f),'over 10',sum(r['off']>10 for r in f),'| over 10 1 s later',sum(r['off_1s']>10 for r in f),'| good but >10', sum(r['success'] and r['off']>10 for r in g))
