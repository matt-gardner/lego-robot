import numpy as np,json
z=np.load('/mnt/data/lego-planner-takeover/results/r1-compare/plans-157-mix2-8noises.npz'); r={(x['run'],x['attempt'],x['decision']):x for x in json.load(open('/tmp/planner/why-way.json'))}
k=list(zip(z['run'].tolist(),z['attempt'].tolist(),z['decision'].tolist())); m=np.degrees(np.median(z['plan mix2'][:,:,-1,4],1)-z['applied'][:,4]); d=dict(zip(k,m)); out=[]
for x in k:
    for g in(1,2):
        y=(x[0],x[1],x[2]+g)
        if y in d and abs(d[x]-d[y])>=10 and abs(r[x]['need_from_order_deg']-r[y]['need_from_order_deg'])<=3: out.append(dict(run=x[0],attempt=x[1],a=x[2],b=y[2],middle_a=round(d[x],1),middle_b=round(d[y],1),need=round(r[x]['need_from_order_deg'],1)))
json.dump(out,open('/mnt/data/lego-planner-takeover/results/r1-compare/near-right-swap-pairs.json','w'),indent=0); print(len(out),'pairs',len({o['attempt'] for o in out}),'attempts')
for o in out: print(o['attempt'][-8:],o['a'],o['b'],o['middle_a'],o['middle_b'],o['need'])
