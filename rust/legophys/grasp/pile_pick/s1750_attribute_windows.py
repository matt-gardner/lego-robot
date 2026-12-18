"""Read passive s1750 PLACE ledger capture. No world, solver steps or counterfactuals.
All exported values µJ except where named. Pair work is on pile bodies, not on motors.
Original excess = dKE + dPE - tick-average W_arm. Stage midpoint work uses the
matching pre/post solve *or stabilization* velocities from this same replay.
"""
import collections, gzip, hashlib, json, pickle, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

class PrimitivesOnly(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError(f'not a primitive record: {module}.{name}')

root = Path(sys.argv[1]); meta=json.loads((root/'meta.json').read_text()); raw=root/'windows.pickle.gz'
# Supports an early look after all 250 captured ticks/frame checks; clearly mark as preliminary.
partial='--preliminary' in sys.argv
if partial: assert json.loads((root/'through_windows.json').read_text())['tick']==3050
else:
    replay=json.loads((root/'replay.json').read_text()); assert replay['bit_exact_all_frames'] and replay['frames']==547
    with raw.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==replay['window_archive_sha256']
mp=meta['mass_properties']; M=np.array([p['mass_kg'] for p in mp]); C=np.array([p['center_of_mass_m'] for p in mp]); I=np.array([p['tensor_kg_m2'] for p in mp]); n=len(M); dt=meta['dt']; g=9.81

def energies(state):
    P,V=map(np.asarray,state[:2]); R=Rotation.from_quat(P[:,[4,5,6,3]]).as_matrix(); spin=np.einsum('nji,nj->ni',R,V[:,3:]); ke=(M*(V[:,:3]**2).sum(1)+np.einsum('ni,nij,nj->n',spin,I,spin))*.5
    return ke,M*g*(P[:,2]+np.einsum('nj,nj->n',R[:,2,:],C)),V

def ep(x):return ('J'+str(x['link_id']) if x['kind']=='arm' else 'S' if x['kind']=='static' else 'B'+str(x['body_id']-1))
def u(x):return float(x*1e6)
def entry(body):return {'body':body,'part':meta['parts'][body]}

def vector():return np.zeros(2)

def summarize(A):
    dk,dp,pr,integ,gt,gs,at,ast,st,ss,pt,ps=A.T
    x=dict(dKE=dk,dPE=dp,dE=dk+dp,Wproj=pr,PE_from_integrator_motion=integ,PE_not_in_motion_or_corrections=dp-integ-pr,
           Wgravity_tick=gt,Wgravity_stage=gs,Warm_tick=at,Warm_stage=ast,Wstatic_tick=st,Wstatic_stage=ss,Wpile_tick=pt,Wpile_stage=ps,
           KE_closure_tick=dk-at-pt-st-gt,KE_closure_stage=dk-ast-ps-ss-gs,PE_integrator_plus_gravity_tick=integ+gt,
           PE_integrator_plus_gravity_stage=integ+gs,excess_original=dk+dp-at,excess_stage=dk+dp-ast,arm_stage_minus_tick=ast-at)
    return x

bins=[]; q_ends=[]; count=collections.Counter(); dropped=0;fallback=0; missing=set(); max_pe_miss=max_ke_miss=0.; ticks=[]
with gzip.open(raw,'rb') as fh:
    for bin_no in range(5):
        A=np.zeros((n,12)); pairs=collections.defaultdict(vector); sources=collections.defaultdict(vector); proj=collections.Counter(); arm_pos_neg=collections.defaultdict(vector); flagmeta=collections.Counter()
        for k in range(50):
            i,phase,pre,post,led=PrimitivesOnly(fh).load(); assert i==2800+50*bin_no+k
            if k==0:q_ends.append([pre[2][5]])
            if k==49:q_ends[-1].append(post[2][5]);
            ke0,pe0,v0=energies(pre);ke1,pe1,v1=energies(post); tV=(v0+v1)/2; K=led['substeps'];count[f'substeps={K}']+=1
            for key in ('body_velocity_impulses_complete','arm_metadata_misses','missing_producers','arm_final_pass_observed'):
                flagmeta[f'{key}:{led[key]}']+=1
            missing.update(led['missing_producers']);dropped+=led['dropped_records'];T=np.zeros_like(A);T[:,0]=ke1-ke0;T[:,1]=pe1-pe0; T[:,4]=-M*g*dt*tV[:,2]
            sv={(v['body_id'],v['substep'],v['stage']):np.array(v['velocity_world_mps']+v['spin_world_rad_s']) for v in led['body_velocities']}; stage={}
            for (bid,s,ph),vel in sv.items():
                if ph in ('pre_solve','pre_stabilize'):
                    stage[bid,s,ph]=(vel+sv[bid,s,'post_'+ph[4:]])*.5
                if ph=='pre_gravity':T[bid-1,5]+=-M[bid-1]*g*dt/K*(vel[2]+sv[bid,s,'pre_solve'][2])*.5
            for c in led['pose_corrections']:
                bid=c['endpoint']['body_id'];
                if bid:
                    b=bid-1; v=M[b]*g*c['com_translation_world_m'][2]; T[b,2]+=v;proj[(b,c['producer'])]+=v
            for s in led['integration_steps']:
                b=s['body_id']-1;T[b,3]+=M[b]*g*s['com_displacement_world_m'][2]
            for r in led['pairs']:
                ea,eb=r['a'],r['b']; key=':'.join((ep(ea),ep(eb),r['producer'],r['phase'])); J=np.asarray(r['impulse_on_b_world_ns']); pair_sum=np.zeros(2)
                for side,me,ot,sgn in [('a',ea,eb,-1),('b',eb,ea,1)]:
                    if me['kind']!='pile':continue
                    b=me['body_id']-1; ph='pre_stabilize' if r['phase']=='stabilization' else 'pre_solve'; vs=stage.get((b+1,r['substep'],ph)); fallback+=int(vs is None); vs=tV[b] if vs is None else vs
                    lr=np.r_[sgn*J,r[f'moment_on_{side}_about_reference_world_nms']]; wr=np.array([lr@tV[b],lr@vs]); start={'arm':6,'static':8,'pile':10}[ot['kind']];T[b,start:start+2]+=wr;pair_sum+=wr
                    if ot['kind']=='arm':arm_pos_neg[(ep(ot),b,'positive')]+=np.maximum(0,wr);arm_pos_neg[(ep(ot),b,'negative')]+=np.minimum(0,wr)
                pairs[key]+=pair_sum;sources[r['producer']+':'+r['phase']]+=pair_sum
            z=summarize(T); max_pe_miss=max(max_pe_miss,abs(z['PE_not_in_motion_or_corrections']).max());max_ke_miss=max(max_ke_miss,abs(z['KE_closure_stage']).max());ticks.append(dict(end_s=(i+1)*dt,**{k:u(v.sum()) for k,v in z.items()}));A+=T
        Z=summarize(A);tot={k:u(v.sum()) for k,v in Z.items()}; original=meta['windows'][bin_no]['excess_uJ']; tot['reconstructed_minus_reported']=tot['excess_original']-original
        bins.append(dict(t_start_s=meta['windows'][bin_no]['t_start_s'],t_end_s=meta['windows'][bin_no]['t_end_s'],phase=phase,original_flag_uJ=original,gripper_q_start_end_rad=q_ends[-1],totals_uJ=tot,
             per_body_uJ=[dict(**entry(b),**{k:u(v[b]) for k,v in Z.items()}) for b in range(n)],
             pairs_uJ_tick_stage={a:[u(x) for x in v] for a,v in pairs.items()},producer_uJ_tick_stage={a:[u(x) for x in v] for a,v in sources.items()},
             projection_uJ_by_body_producer={f'{b}:{s}':u(v) for (b,s),v in proj.items()},jaw_row_work_uJ_tick_stage={f'{j}:B{b}:{s}':[u(x) for x in v] for (j,b,s),v in arm_pos_neg.items()},ledger_flags=flagmeta))
out=dict(preliminary=partial,source=meta['source_sha256'],max_abs_tick_body_PE_unaccounted_uJ=u(max_pe_miss),max_abs_tick_body_KE_closure_residual_stage_uJ=u(max_ke_miss),substep_count_histogram=count,untagged_endpoint_fallbacks=fallback,dropped_ledger_records=dropped,missing_producers=sorted(missing),windows=bins,ticks=ticks)
(root/('preliminary.json' if partial else 'decomposition.json')).write_text(json.dumps(out,indent=1)+'\n')
for win in bins:print(win['t_start_s'],{k:round(win['totals_uJ'][k],5) for k in ['dE','Warm_tick','Warm_stage','excess_original','excess_stage','Wproj','KE_closure_stage','PE_integrator_plus_gravity_tick','PE_integrator_plus_gravity_stage','Wstatic_stage','Wpile_stage']},flush=True)
