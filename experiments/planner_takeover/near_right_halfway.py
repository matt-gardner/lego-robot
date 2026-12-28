import json,numpy as np
from collections import Counter
r={(x['run'],x['attempt'],x['decision']):x for x in json.load(open('/tmp/planner/why-way.json'))}
z=np.load('/mnt/data/lego-planner-takeover/results/r1-compare/plans-157-mix2-8noises.npz'); k=list(zip(z['run'],z['attempt'],z['decision'].tolist()))
R=np.degrees(z['plan mix2'][:,:,-1,4]-z['applied'][:,None,4]); s=[r[x] for x in k]; h=lambda d:(d+90)%180-90
n=np.array([x['need_from_order_deg'] for x in s]); m=np.median(R,1); a=np.array([x['attempt'] for x in s])
w=(m*n<0)&(abs(m)>5)&((np.sign(R)==-np.sign(n)[:,None]).sum(1)>=7); ok=(m*n>0)&(abs(m)>5)&((np.sign(R)==np.sign(n)[:,None]).sum(1)>=7)
def middles(x,need):
    oth=[o for o,_ in x['fits']+x['sides'] if abs(h(o-need))>=60]
    out=[]
    for o in oth:
        d=(o-need)%180   # both ways round
        out+=[h(need+d/2),h(need+d/2+90)]
    return out
def near(x,need,v,tol=8):
    M=middles(x,need); return min((abs(h(v-q)) for q in M),default=None)
big=abs(m)>10
for name,q in(('convinced wrong',w),('large middle, wrong',big&(m*n<0)),('large middle, right',big&(m*n>0))):
    I=np.flatnonzero(q); has=[i for i in I if near(s[i],n[i],m[i]) is not None]; hit=[i for i in has if near(s[i],n[i],m[i])<=8]
    # chance: mirror the plan about 0 and about need
    ch=np.mean([near(s[i],n[i],h(n[i]+sg*abs(h(m[j]-n[j]))))<=8 for i in has for j in I for sg in(-1,1)]) if has else 0
    print(f'{name}: {len(I)} states/{len(set(a[I]))} attempts; with a second direction across: {len(has)}/{len(set(a[has]))}; within 8 deg of halfway: {len(hit)}/{len(set(a[hit])) if hit else 0} attempts; chance {ch:.0%}')
for i in np.flatnonzero(w|(big)): print(a[i][-8:],s[i]['pile'],s[i]['decision'],'BAD' if m[i]*n[i]<0 else 'ok ','need',round(n[i]),'mid',round(m[i]),'sd',round(R[i].std(ddof=1)),'halfways',sorted({round(q) for q in middles(s[i],n[i])}),'off',None if near(s[i],n[i],m[i]) is None else round(near(s[i],n[i],m[i])),'long',s[i]['longer'])
