import json,glob,collections,numpy as np,sys
sys.path.insert(0,'/workspace/lego-planner/scripts')
from pathlib import Path
from report_takeover import first_close
run=sys.argv[1] if len(sys.argv)>1 else 'real'
pc=lambda v:'%.0f (%.0f..%.0f)'%tuple(np.percentile(v,[50,25,75])) if len(v) else '-'
A=[(json.load(open(p)),np.load(p[:-5]+'.npz')) for p in sorted(glob.glob(f'/tmp/planner/{run}/*.json'))]
G=collections.defaultdict(list)
for a,f in A: G[a['attempt']['start_kind'],a['attempt']['success']].append((a,f))
for key,g in sorted(G.items()):
    first=[];hover=[];hs=[];nev=0;aimclose=[]
    byt=collections.defaultdict(list)
    for a,f in g:
        rows=a['decisions'];close=first_close(a) or 99
        pre=[r for r in rows if r['time_s']<=close and r['stage']=='before contact']
        info=[]
        for r in pre:
            hand=f[f"policy_site_{r['decision']}"][0];
            if not r['success']: info.append(None);continue
            gr=np.array(r['tries'][-1].get('grasp') or np.r_[hand,1,0,0,0])[:3];to=np.array(r['toward'][:3])
            u=gr[:2]/np.linalg.norm(gr[:2]);d=to-gr;h=hand-gr
            info.append(dict(t=r['time_s'],aim_short=-(d[:2]@u)*1e3,aim_side=(u[0]*d[1]-u[1]*d[0])*1e3,aim_up=d[2]*1e3,aim=np.linalg.norm(d[:2])*1e3,hand_short=-(h[:2]@u)*1e3,hand_up=h[2]*1e3,deg=r.get('aim_deg',0)))
        for r,i in zip(pre,info):
            byt[r['time_s']].append((r['success'],r['tries'][0]['success'],i))
        k=len(info)
        while k and info[k-1] and info[k-1]['aim']>15: k-=1
        if k<len(info) and info[k]: first.append((info[k]['t'],info[k]['aim_short'],info[k]['aim_side'],info[k]['aim_up'],pre[k]['success']))
        else: nev+=1
        hv=[(r,i) for r,i in zip(pre,info) if 2.5<=r['time_s']]
        hover+=[r['success'] for r,i in hv];hs+=[i['hand_short'] for r,i in hv if i]
    print('\n',key,len(g),'attempts')
    print('  plan more than 15 mm (level) from the nearest working grasp, and stays so until the first closing or contact:',len(first),'attempts; not so:',nev)
    if first:
        x=np.array(first);print('   first such decision at',pc(x[:,0]),'s; short by',pc(x[:,1]),' side',pc(abs(x[:,2])),' up',pc(x[:,3]),' saved then',int(x[:,4].sum()),'/',len(x)); print('   times',collections.Counter(x[:,0].tolist()).most_common(8))
    print('  hovering decisions (from 2.5 s, before contact/closing): saved',sum(hover),'/',len(hover),'; grasp lies further out than hand by',pc(hs),'mm; further out in',sum(np.array(hs)>5),', nearer in',sum(np.array(hs)<-5))
    for t in sorted(byt)[:14]:
        v=byt[t];i=[x[2] for x in v if x[2]]
        if len(v)>=3: print('   t%.1f n%d saved %d first %d | aim short %s side %s up %s level %s'%(t,len(v),sum(x[0] for x in v),sum(x[1] for x in v),pc([x['aim_short'] for x in i]),pc([abs(x['aim_side']) for x in i]),pc([x['aim_up'] for x in i]),pc([x['aim'] for x in i])))
