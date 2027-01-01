import json,re,sys
from collections import Counter
q=sys.argv[1]; A=[json.loads(l) for l in open('/mnt/data/lego-planner-takeover/loop/plays/attempts.jsonl') if '"attempt": "'+q in l]
print(len(A),Counter((a['command'],a['success']) for a in A))
n=g=0; first=[]; bad=Counter(); good=Counter(); long=0
for l in open('/tmp/planner/loop-worker.log'):
    if ' '+q not in l: continue
    m=re.search(r'handed over (\d+)(?: of \d+)? first answer (\S+) s',l)
    if not m: continue
    n+=1; g+=m[1]!='0'; first+=[] if m[2]=='None' else [float(m[2])]
    for k,r,a in re.findall(r"\('([^']*)', '([^']*)', (\[[^\]]*\]|None)",l):
        if a=='[]': good[k]+=1
        else: bad[(a if a!='None' else r)[:48]]+=1
        long+='not the short side' in a
first.sort(); print('failed looked at',n,'with answer',g,'first answer s 50/90/max',[first[int((len(first)-1)*x)] for x in(.5,.9,1)] if first else None); print('good',good); print('not',bad.most_common(12),'long twin',long)
