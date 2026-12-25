"""Hovering states of whole attempts: does the planner go sideways at that height or rise first, and do similar states get the same?"""
import json,glob,collections,numpy as np
rows=[]
for p in sorted(glob.glob('/tmp/planner/real/*.json')):
    d=json.load(open(p))
    if d['attempt']['start_kind']!='whole': continue
    f=np.load(p[:-5]+'.npz')
    for r in d['decisions']:
        if r['stage']!='before contact' or r['time_s']<2.5 or not r['success']: continue
        k=r['decision'];S=f[f'site_{k}'];t=r['tries'][-1]
        if r['kind']!='straight': rows.append((r['name'],r['time_s'],r['kind'],None,None,None,None,r['jaw']));continue
        g=np.array(t['grasp'][:3]);n=max(2,int(t['way_s']*30));W=S[:n];lvl=np.linalg.norm(W[0,:2]-g[:2])*1e3
        rows.append((r['name'],r['time_s'],'straight',t['bend_mm'],(W[:,2].max()-W[0,2])*1e3,lvl,(W[0,2]-g[2])*1e3,r['jaw']))
print(len(rows),collections.Counter(r[2] for r in rows))
def show(name,v):
    if not v: return
    a=np.array([r[3:7] for r in v],float)
    print(name,len(v),'via-height',sorted(collections.Counter(a[:,0].tolist()).items()),'rise median %.0f, 25-75 %.0f..%.0f'%tuple(np.percentile(a[:,1],[50,25,75])),'rise<3mm %.2f 3-10 %.2f >10 %.2f'%((a[:,1]<3).mean(),((a[:,1]>=3)&(a[:,1]<=10)).mean(),(a[:,1]>10).mean()))
s=[r for r in rows if r[2]=='straight'];show('all',s)
low=[r for r in s if r[6]<25 and r[5]>15];show('low (<25 mm above the grasp) and >15 mm beside',low)
for a,b in ((0,15),(15,30),(30,50),(50,200)): show(f'low, beside {a}-{b}',[r for r in s if r[6]<25 and a<=r[5]<b])
show('high (>=25)',[r for r in s if r[6]>=25])
by=collections.defaultdict(list)
for r in rows: by[r[0]].append(r)
same=flip=0
for v in by.values():
    for a,b in zip(v,v[1:]):
        if a[2]==b[2]=='straight' and abs(b[1]-a[1]-.5)<.01 and a[6]<25 and b[6]<25 and abs(a[5]-b[5])<5 and abs(a[6]-b[6])<5:
            same+=1;flip+=abs(a[4]-b[4])>8
print('neighbouring, nearly equal low states',same,'with rises differing by >8 mm',flip,'attempts',len({r[0] for r in low}))
