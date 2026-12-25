import json,numpy as np
R=json.load(open('/tmp/planner/training.json'))
pc=lambda v:' '.join('%.0f'%x for x in np.percentile(v,[5,25,50,75,95]))
for ph in ('grasp','place'):
    G=[r for r in R if r['phrase']==ph]
    print(ph,len(G),'recordings; reach p5 25 50 75 95:',pc([r['reach'] for r in G]),'| share >225: %.2f, >240: %.2f'%(np.mean([r['reach']>225 for r in G]),np.mean([r['reach']>240 for r in G])))
    print('duration to close',pc([r['T'][-1]*100 for r in G]),'(1/100 s)')
    for t in (1.,1.5,2.,2.5,3.,3.5):
        k=[int(np.argmin(abs(np.array(r['T'])-t))) for r in G]
        rad=np.array([r['rad'][i] for r,i in zip(G,k)]);side=np.array([r['side'][i] for r,i in zip(G,k)]);up=np.array([r['up'][i] for r,i in zip(G,k)]);reach=np.array([r['reach'] for r in G]);hand=np.array([r['hand'][i] for r,i in zip(G,k)])
        far=reach>225
        print(' t',t,'radial',pc(rad),'| far ones',pc(rad[far]),'| side',pc(side),'| up',pc(up),'| slope hand~piece %.2f corr %.2f'%(np.polyfit(reach,hand,1)[0],np.corrcoef(reach,hand)[0,1]))
    # stands short, then moves out: slow (<40 mm/s), within 100 mm above, >10 mm short; later at close not short by that
    n=dict(short10=0,short20=0);slow=[]
    for r in G:
        T,rad,side,up=(np.array(r[k]) for k in('T','rad','side','up'));P=np.c_[rad,side,up]
        v=np.linalg.norm(np.gradient(P,axis=0),axis=1)/np.gradient(T)
        end=rad[-1]
        for m in (10,20):
            n[f'short{m}']+=bool(((v<40)&(up<100)&(rad<end-m)&(T>1)).any())
    print(' stands (<40 mm/s, <100 mm above) and then moves outward >10 mm:',n['short10'],' >20 mm:',n['short20'],'of',len(G))
    e=[r['rad'][-1] for r in G];print(' radial at close',pc(e))
