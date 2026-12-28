import json,sys,numpy as np
sys.path[:0]=['src','scripts','experiments/planner_takeover']
from pathlib import Path
import place_error
E=Path('/mnt/data/lego-planner-takeover'); place_error.begin(E/'data'); arm=place_error.ARM
r=json.load(open('/tmp/planner/why-mix2.json')); near=json.load(open(E/'results/r1-compare/near-right-play.json'))
win=np.load(E/'results/r1-compare/plans-157-mix2.npz'); at={(a,b,int(c)):n for n,(a,b,c) in enumerate(zip(win['run'],win['attempt'],win['decision']))}
for x in r:
    f=E/f"other-commands/{x['run']}/attempts"; m=np.load(f/'motion'/f"{x['attempt']}.npz"); t=round(float(np.load(f/'decisions'/f"{x['attempt']}.npz")['time_s'][x['decision']])/.002)
    j=m['tick_joint_positions_rad'].astype(float); x['way']=float(np.linalg.norm(arm.site(j[t])[:3]-arm.site(j[max(0,t-250)])[:3])*1e3)
    x['nth']=near[x['run']][x['attempt']].index(x['decision']); k=at[x['run'],x['attempt'],x['decision']]; x['win']=float(np.degrees(win['plan winner'][k,-1,4]-win['applied'][k,4]))
rng=np.random.default_rng(0)
def slope(s,key='roll'):
    n=np.array([y['need_from_order_deg'] for y in s]); q=np.array([y[key] for y in s]); return (n@q)/(n@n)
def show(name,s):
    g={}; [g.setdefault(y['attempt'],[]).append(y) for y in s]; ks=list(g)
    b=[slope([y for k in rng.choice(len(ks),len(ks)) for y in g[ks[k]]]) for _ in range(2000)]
    L=[y for y in s if abs(y['roll'])>10]; w=sum(y['roll']*y['need_from_order_deg']<0 for y in L)
    print(f"{name:34} n {len(s):3} attempts {len(ks):2} | slope0 {slope(s):5.2f} ({np.percentile(b,5):.2f} to {np.percentile(b,95):.2f}) | over 10: {len(L)}, wrong {w} | need {np.mean([y['need'] for y in s]):.1f} left mean {np.mean([y['left'] for y in s]):.1f} | winner left {np.mean([abs((y['need_from_order_deg']-y['win']+90)%180-90) for y in s]):.1f}")
show('all',r)
show('still (<2 mm in 0.5 s)',[x for x in r if x['way']<2]); show('2-10 mm',[x for x in r if 2<=x['way']<10]); show('moving (10+)',[x for x in r if x['way']>=10])
show('first near decision',[x for x in r if x['nth']==0]); show('later',[x for x in r if x['nth']>0])
for lo,hi in((0,5),(5,15),(15,30)): show(f'need {lo}-{hi}',[x for x in r if lo<=x['need']<hi])
show('without pile_1247 attempt',[x for x in r if x['pile']!='pile_1247'])
show('still, without 1247',[x for x in r if x['way']<2 and x['pile']!='pile_1247'])
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(r, indent=0))
print('large wrong: way', [round(x['way'],1) for x in r if abs(x['roll'])>10 and x['roll']*x['need_from_order_deg']<0])
g={}
for x in r: g.setdefault(x['attempt'],[]).append(x)
print('same hand (still) in a row: planned rolls, need')
for a,s in g.items():
    q=[y for y in s if y['way']<2]
    if len(q)>=3: print(a[-13:],q[0]['pile'],'need',round(np.median([y['need_from_order_deg'] for y in q])),'mix2',[round(y['roll']) for y in q],'winner',[round(y['win']) for y in q])
