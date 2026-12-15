#!/usr/bin/env python3
"""Standard-library-only read-only dry-friction ledger/KKT audit. ZERO engines."""
import argparse
import hashlib
import json
import math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=Path('/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1')
EPS=2.220446049250313e-16
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def finite(v):
    if isinstance(v,dict):return all(finite(x) for x in v.values())
    if isinstance(v,list):return all(finite(x) for x in v)
    return not isinstance(v,float) or math.isfinite(v)
def maximum(v):return max(map(abs,v),default=0.)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    run=OUT/'dry-friction-001-run';start=read(run/'STARTED.json');result=read(run/'COMPLETE.json')
    spec=read(ROOT/'rust/legophys/REFERENCE_DRY_FRICTION_V1_SPEC.json');old=read(ROOT/'rust/legophys/REFERENCE_SUITE_V1_SPEC.json')
    assert result['status']=='complete' and not (run/'STOPPED.json').exists()
    assert sha(start['binary'])==start['binary_sha256']=='ca63d8561e191e0730c890fcb51b3ae3f875a11f25e1ef692c0376e70a919169'
    assert sha(ROOT/'rust/legophys/REFERENCE_DRY_FRICTION_V1_SPEC.json')==start['spec_sha256']
    assert sha(ROOT/'rust/legophys/REFERENCE_DRY_FRICTION_V1_LAW.md')==spec['law_sha256']
    assert sha(OUT/'dry-friction-001-build/n6-zero-friction-final.json')==start['n6_zero_friction_packet_sha256']=='5c1699d990ec91bcceca139b1d587e1b7a3ab6f685d022b287cb9a1a4f6b756f'
    native=[json.loads(line) for line in (run/'rust-states.jsonl').read_text().splitlines()]
    assert finite(native) and finite(result) and len(result['slots'])==3
    dt=.002;limit=dt*.052;details=[];steps=0;friction_records=0
    max_velocity_equation_error=0.;max_kkt=0.;max_energy_equation_error=0.;max_drift=0.;max_motor_error=0.
    for slot,outcome in zip(spec['slots'],result['slots']):
        name,n=slot['id'],slot['steps'];raw=[r for r in native if r['slot']==name];r=[r for r in raw if 'step' in r]
        ref=[json.loads(line) for line in (run/f'mujoco-{name}.jsonl').read_text().splitlines()]
        assert finite(ref) and [x['step'] for x in r]==[x['step'] for x in ref]==list(range(n+1))
        assert raw[0]['event']=='begin' and raw[-1]['event']=='complete' and raw[-1]['steps']==n
        assert outcome==read(run/f'outcome-{name}.json') and outcome['slot']==name
        assert all(x['contacts']==0 and all(t==1 for t in x['constraint_types']) for x in ref)
        errors=dict(angle_rad=max(abs(x-y) for ra,ma in zip(r,ref) for x,y in zip(ra['q'],ma['q'])),
            angular_velocity_rad_s=max(abs(x-y) for ra,ma in zip(r,ref) for x,y in zip(ra['dq'],ma['dq'])))
        if name=='arm':errors['applied_torque_Nm']=max(abs(x-y) for ra,ma in zip(r[1:],ref[1:]) for x,y in zip(ra['applied_motor_Nm'],ma['applied_motor_Nm']))
        assert errors==outcome['parity_errors'] and outcome['parity_bounds']==slot['parity_bounds']
        if outcome['reference_adequacy']=='unsuitable':assert outcome['rust_parity']=='not assessable'
        else:assert outcome['rust_parity']=='pass' and all(v<=slot['parity_bounds'][k] for k,v in errors.items())
        max_force=0.;max_positive_work=0.
        for previous,current in zip(r,r[1:]):
            d=current['joint_friction'];N=len(current['q']);W=d['inverse_mass'];p=d['friction_impulse_Nm_s'];free=d['free_dq'];post=d['post_kick_dq']
            assert len(p)==len(post)==N and N in (1,6) and d['dt_s']==dt and d['frictionloss_Nm']==[.052]*N
            assert d['faces']==3**N and d['pre_dq']==previous['dq']
            assert maximum([post[i]-current['dq'][i] for i in range(N)])<1e-14
            assert all(-limit<=x<=limit for x in p)
            response=[sum(W[i][j]*p[j] for j in range(N)) for i in range(N)]
            err=maximum([post[i]-free[i]-response[i] for i in range(N)])
            max_velocity_equation_error=max(max_velocity_equation_error,err)
            norm=max(sum(abs(x) for x in row) for row in W)
            tolerance=512*EPS*max(1e-12,maximum(free)+norm*maximum(p))
            assert err<=tolerance
            kkt=max(abs(post[i]) if -limit<p[i]<limit else max(0.,-post[i]) if p[i]==-limit else max(0.,post[i]) for i in range(N))
            assert kkt<=tolerance and abs(kkt-d['kkt_velocity_error_rad_s'])<=tolerance
            max_kkt=max(max_kkt,kkt)
            energy=.5*sum(p[i]*response[i] for i in range(N))+sum(free[i]*p[i] for i in range(N))
            eerr=abs(energy-d['friction_energy_change_J']);max_energy_equation_error=max(max_energy_equation_error,eerr)
            assert eerr<=512*EPS*max(1e-12,abs(energy)) and energy<=512*EPS*max(1e-12,abs(energy))
            drift=maximum([current['q'][i]-(previous['q'][i]+dt*current['dq'][i]+0.) for i in range(N)])
            max_drift=max(max_drift,drift);assert drift<1e-14
            max_force=max(max_force,maximum(p)/dt)
            work=sum(p[i]*post[i] for i in range(N));max_positive_work=max(max_positive_work,work)
            assert work<=tolerance*sum(abs(x) for x in p)
            if name=='arm':
                assert current['contact_rows']==0 and current['pre_dq']==d['pre_dq']
                command=old['cases'][4]['command_Nm']
                motor_error=maximum([d['actual_motor_Nm'][i]-(command[i]-3.331*d['pre_dq'][i]) for i in range(6)])
                max_motor_error=max(max_motor_error,motor_error);assert motor_error<1e-12
                assert maximum(d['actual_motor_Nm'])<2.94
            else:assert d['actual_motor_Nm']==[0.]
            friction_records+=1
        rec=dict(slot=name,steps=n,reference_adequacy=outcome['reference_adequacy'],rust_parity=outcome['rust_parity'],parity_errors=errors,
            native_max_friction_torque_Nm=max_force,native_max_positive_friction_work_J=max_positive_work)
        if name=='hold':rec.update(native_angle_drift_rad=max(abs(row['q'][0]-.3) for row in r),native_max_rate_rad_s=max(abs(row['dq'][0]) for row in r))
        if name=='slip':rec.update(native_terminal_q_rad=r[-1]['q'][0],native_terminal_rate_rad_s=r[-1]['dq'][0],native_peak_speed_rad_s=max(abs(row['dq'][0]) for row in r))
        details.append(rec);steps+=n
    assert steps==friction_records==450==start['rust_steps']==start['mujoco_steps']==result['rust_steps']==result['mujoco_steps']
    assert start['other_case_steps']==start['warmup_steps']==result['other_case_steps']==0
    preserved={}
    for folder in ['baseline-001-checkpoint-001','hinge-001-checkpoint-001']:
        checkpoint=OUT/folder;manifest=read(checkpoint/'manifest.json')
        for name,pin in manifest['files'].items():assert sha(checkpoint/name)==pin['sha256'] and (checkpoint/name).stat().st_size==pin['bytes']
        preserved[folder]=dict(manifest_sha256=sha(checkpoint/'manifest.json'),payloads=len(manifest['files']))
    receipt=dict(status='PASS_READ_ONLY',engine_imports=0,new_engine_steps=0,all_slots=details,actual_friction_records=friction_records,
        max_velocity_equation_error_rad_s=max_velocity_equation_error,max_KKT_error_rad_s=max_kkt,
        max_friction_energy_equation_error_J=max_energy_equation_error,max_coordinate_drift_error_rad=max_drift,max_actual_motor_algebra_error_Nm=max_motor_error,
        old_checkpoints_rehashed_unchanged=preserved,complete_sha256=sha(run/'COMPLETE.json'),native_raw_sha256=sha(run/'rust-states.jsonl'),
        warning='One adequate slip/deceleration PASS; hold and arm soft references UNSUITABLE => NOT ASSESSABLE. Engine NOT fully qualified; original grasp-slip RED preserved.')
    with a.out.open('x') as f:json.dump(receipt,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
