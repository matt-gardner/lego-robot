import json,numpy as np,collections
R=json.load(open('/tmp/planner/approach.json'))
def at(r):
    t=r['shut_t'] if r['shut_t'] is not None else r['closest_t']
    k=min(len(r['radial'])-1,int(round(t/.5)));return r['radial'][k],r['side'][k],r['up'][k],t
for kind in ('whole','late','late beside'):
  for ok in (False,True):
    G=[r for r in R if r['kind']==kind and r['success']==ok]
    if not G: continue
    a=np.array([at(r) for r in G]);q=lambda x:'%.0f (%.0f..%.0f)'%tuple(np.percentile(x,[50,25,75]))
    print(kind,'ok' if ok else 'failed',len(G),'| at first close: radial',q(a[:,0]),'side',q(a[:,1]),'|side|',q(abs(a[:,1])),'up',q(a[:,2]),'t',q(a[:,3]),'| short by>10mm:',sum(a[:,0]<-10),' beyond>10:',sum(a[:,0]>10),'side>10:',sum(abs(a[:,1])>10),'never shut',sum(r['shut_t'] is None for r in G),'lift after shut >30mm:',sum(r['shut_t'] is not None and max(r['up'][int(r['shut_t']/.5):])-r['shut_up']>30 for r in G),'wrong piece nearest at low',sum(r['nearest_at_low']!=r['target'] for r in G))
W=[r for r in R if r['kind']=='whole' and not r['success']]
x=np.array([r['reach'] for r in W]);y=np.array([at(r)[0] for r in W]);print('reach vs radial corr',np.corrcoef(x,y)[0,1])
for a,b in ((150,175),(175,200),(200,225),(225,240),(240,262)):
    m=(x>=a)&(x<b);print(a,b,m.sum(),'median radial',np.median(y[m]) if m.any() else '')
az=np.array([abs(r['az']) for r in W]);
for a,b in ((0,20),(20,45),(45,80)): m=(az>=a)&(az<b);print('az',a,b,m.sum(),np.median(y[m]))
# trajectory over time
for ok in (False,True):
    G=[r for r in R if r['kind']=='whole' and r['success']==ok]
    print('t radial side up plan_hor plan_up speed')
    for k in range(0,17):
        v=[(r['radial'][k],r['side'][k],r['up'][k],r['plan_hor'][k],r['plan_up'][k],r['speed'][k]) for r in G if k<len(r['speed']) and k<len(r['plan_hor'])]
        print(k*.5,len(v),np.round(np.median(v,0)))
