import numpy as np,cv2
E='/mnt/data/lego-planner-takeover/'
f=np.load(E+'results/r1-compare/plans-157-mix2-8noises.npz')
import json; r={(x['run'],x['attempt'],x['decision']):x for x in json.load(open('/tmp/planner/why-way.json'))}
want=[('410097',16),('410097',23),('410097',24),('410097',26),('410002',10),('410043',12),('410103',9),('410004',10),('410028',11),('43004',18),('43058',14),('43064',9)]
cells=[]
for w,d in want:
    n=next(i for i in range(157) if f['attempt'][i].endswith('-'+w) and f['decision'][i]==d); key=(str(f['run'][n]),str(f['attempt'][n]),d); x=r[key]
    z=np.load(E+f"other-commands/{key[0]}/attempts/decisions/{key[1]}.npz"); im=z['images'][d,0].transpose(1,2,0).copy()
    b=z['entity_box'][d,0]; m=np.degrees(np.median(f['plan mix2'][n,:,-1,4])-f['applied'][n,4])
    im=cv2.resize(im,(420,315),interpolation=cv2.INTER_CUBIC)
    cap=np.full((44,420,3),255,np.uint8); cv2.putText(cap,f"{x['pile']} d{d}",(6,17),0,.5,(0,0,0),1,cv2.LINE_AA); cv2.putText(cap,f"needs {x['need_from_order_deg']:+.0f}, plans {m:+.0f} (middle of 8)",(6,37),0,.5,(180,0,0) if m*x['need_from_order_deg']<0 else (0,110,0),1,cv2.LINE_AA)
    cells.append(np.vstack([im,cap]))
s=np.vstack([np.hstack(cells[i:i+4]) for i in (0,4,8)]); cv2.imwrite('/tmp/planner/panel.png',s[...,::-1])
