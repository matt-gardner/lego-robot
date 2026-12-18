"""Physical-path diagnostic: impulses/h dotted with the actual post-stabilize velocities
used to integrate each pile body over h. Compare to observed jaw-side contact point motion.
No alternate gate; the discrepancy with discrete work-energy is explicitly retained.
"""
import collections, gzip,json,pickle,sys
from pathlib import Path
import numpy as np
class PrimitivesOnly(pickle.Unpickler):
    def find_class(self,*args):raise ValueError('non-primitive record')
root=Path(sys.argv[1]); decomp=json.loads((root/'preliminary.json').read_text());jaw=json.loads((root/'jaw_motion_work.json').read_text()); out=[]
def ep(x):return 'J'+str(x['link_id']) if x['kind']=='arm' else 'S' if x['kind']=='static' else 'B'+str(x['body_id']-1)
with gzip.open(root/'windows.pickle.gz','rb') as f:
    for binid in range(5):
        c=collections.Counter();pairs=collections.Counter();geo=collections.defaultdict(collections.Counter);body=collections.defaultdict(collections.Counter)
        for k in range(50):
            i,phase,pre,post,led=PrimitivesOnly(f).load(); assert i==2800+50*binid+k
            sv={(v['body_id'],v['substep']):np.array(v['velocity_world_mps']+v['spin_world_rad_s']) for v in led['body_velocities'] if v['stage']=='post_stabilize'}
            for r in led['pairs']:
                key=ep(r['a'])+':'+ep(r['b']);w=wn=0.; two={'S:B4','B4:B23'}; n=r['normal_world'];
                for side,other,sgn in [('a','b',-1),('b','a',1)]:
                    me,ot=r[side],r[other];
                    if me['kind']!='pile':continue
                    b=me['body_id'];v=sv[b,r['substep']]; j=np.asarray(r['impulse_on_b_world_ns'])*sgn; mo=np.asarray(r[f'moment_on_{side}_about_reference_world_nms']);wr=float(j@v[:3]+mo@v[3:])*1e6;c[ot['kind']]+=wr;body[b-1][ot['kind']]+=wr;w+=wr
                    if key in two:
                        jn=sgn*np.asarray(r['normal_impulse_on_b_world_ns']);rr=np.asarray(r['application_point_world_m'])-r[f'moment_reference_{side}_world_m'];wn+=float(jn@v[:3]+np.cross(rr,jn)@v[3:])*1e6
                pairs[key]+=w
                if key in two and np.linalg.norm(r['normal_impulse_on_b_world_ns'])>1e-14:
                    dest=geo[key];gap=r['signed_gap_m']*1e6; cat='overlap' if gap<0 else 'separated';dest[cat+'_rows']+=1;dest[cat+'_signed_normal_work_uJ']+=wn;dest[cat+'_positive_only_normal_work_uJ']+=max(0.,wn);dest['min_gap_um']=min(dest.get('min_gap_um',float('inf')),gap);dest['max_gap_um']=max(dest.get('max_gap_um',float('-inf')),gap)
        du=decomp['windows'][binid]['totals_uJ'];jout=jaw['windows'][binid]['jaw_out_sum_uJ']; a=c['arm'];s=c['static'];p=c['pile'];proj=du['Wproj'];rem=du['dE']-sum(c.values())-proj
        out.append(dict(bin_id=binid,dE=du['dE'],jaw_out=jout,pile_side_arm=a,interface_net=a-jout,static=s,pile_pair=p,projection=proj,drift_remainder=rem,excess_over_jaw_out=du['dE']-jout,contacts_uJ=pairs,body_contact_uJ=body,normal_detail=geo))
(root/'drift_balance.json').write_text(json.dumps(out,indent=2)+'\n')
for win in out:print([round(win[k],5) for k in ['dE','jaw_out','pile_side_arm','interface_net','static','pile_pair','projection','drift_remainder','excess_over_jaw_out']]);print(win['normal_detail'])
