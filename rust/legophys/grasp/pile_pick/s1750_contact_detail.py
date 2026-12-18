"""Inspect gravity-kick sampling for the dominant contacts. Reads the same 250-tick ledger;
no extra replay. The gravity offset is a diagnostic identity, not a new gate or motor-work estimate.
"""
import collections,gzip,json,pickle,sys
from pathlib import Path
import numpy as np

class PrimitivesOnly(pickle.Unpickler):
    def find_class(self,*args):raise ValueError('non-primitive record')
root=Path(sys.argv[1]); assert (root/'through_windows.json').exists(); names={'J5:B42','J4:B84','J5:B84','J4:B87','S:B4','B4:B23'}

def ep(x): return 'J'+str(x['link_id']) if x['kind']=='arm' else 'S' if x['kind']=='static' else 'B'+str(x['body_id']-1)

def arr():return collections.Counter()
wins=[]
with gzip.open(root/'windows.pickle.gz','rb') as f:
    for binid in range(5):
        c=collections.defaultdict(arr); q=[]; com42=[]
        for k in range(50):
            i,phase,pre,post,led=PrimitivesOnly(f).load(); assert i==2800+binid*50+k; q.extend([pre[2][5],post[2][5]]);com42.extend([pre[0][42][:3],post[0][42][:3]])
            sv={(v['body_id'],v['substep'],v['stage']):np.asarray(v['velocity_world_mps']+v['spin_world_rad_s']) for v in led['body_velocities']}
            for r in led['pairs']:
                key=ep(r['a'])+':'+ep(r['b'])
                if key not in names or r['phase']!='solver_final':continue
                for side,sgn in [('a',-1),('b',1)]:
                    if r[side]['kind']!='pile':continue
                    b=r[side]['body_id']; idx=b-1; s=r['substep']; vc=(sv[b,s,'pre_solve']+sv[b,s,'post_solve'])*.5; vt=(np.array(pre[1][idx])+post[1][idx])*.5
                    j=sgn*np.array(r['impulse_on_b_world_ns']); mo=np.asarray(r[f'moment_on_{side}_about_reference_world_nms']); wrench=np.r_[j,mo];
                    # Fraction of midpoint evaluation due solely to pre_solve already including this substep's gravity kick.
                    gravity_shift=.5*(sv[b,s,'pre_solve']-sv[b,s,'pre_gravity']); vpost=sv[b,s,'post_solve']
                    sums=c[key]; sums['stage_uJ']+=float(wrench@vc)*1e6;sums['tick_uJ']+=float(wrench@vt)*1e6;sums['gravity_halfkick_uJ']+=float(wrench@gravity_shift)*1e6
                    sums['stage_minus_gravity_halfkick_uJ']+=float(wrench@(vc-gravity_shift))*1e6;sums['post_solve_velocity_work_proxy_uJ']+=float(wrench@vpost)*1e6
                    for axis in range(3):sums['J'+'xyz'[axis]+'_Ns']+=float(j[axis]);sums['linear_'+'xyz'[axis]+'_uJ']+=float(j[axis]*vc[axis])*1e6
                    sums['spin_uJ']+=float(mo@vc[3:])*1e6
                    n=sgn*np.asarray(r['normal_impulse_on_b_world_ns']);rr=np.asarray(r['application_point_world_m'])-r[f'moment_reference_{side}_world_m'];mn=np.cross(rr,n);sums['normal_uJ']+=float(n@vc[:3]+mn@vc[3:])*1e6
                    sums['friction_and_couple_uJ']+=float((j-n)@vc[:3]+(mo-mn)@vc[3:])*1e6; sums['endpoints']+=1
        wins.append(dict(bin_id=binid,gripper_minmax_rad=[min(q),max(q)],b42_origin_max_shift_mm=float(np.linalg.norm(np.asarray(com42)-com42[0],axis=1).max()*1000),contacts=c))
agg=collections.defaultdict(arr)
for win in wins:
    for key,v in win['contacts'].items():agg[key].update(v)
(root/'contact_detail.json').write_text(json.dumps(dict(windows=wins,total=agg),indent=2)+'\n')
print(json.dumps(agg,indent=2))
