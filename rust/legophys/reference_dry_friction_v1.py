#!/usr/bin/env python3
"""Isolated three-slot dry-friction comparison. prepare/pure: ZERO engine steps.
run: ONE exclusive native invocation and hold/slip/arm MJ trajectories,450 each.
No contact authority, dry-friction tuning, production adoption or retry.
"""
import argparse
import copy
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import time
import traceback
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from scipy.integrate import solve_ivp
import reference_suite_v1 as base

ROOT=Path(__file__).resolve().parents[2]
DIR=ROOT/'rust/legophys'
OLD=DIR/'REFERENCE_SUITE_V1_SPEC.json'
SPEC=DIR/'REFERENCE_DRY_FRICTION_V1_SPEC.json'
OUTROOT=Path('/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1')
XML=Path('/mnt/dockyard/lego-robot-data/lego-canonical/piles/assets/robot-model/so101.xml')
EPS=np.finfo(float).eps


def load():
    s=json.loads(SPEC.read_text());old=json.loads(OLD.read_text());base.schema(old)
    assert s['schema']=='legophys-dry-friction-v1'
    assert base.digest(OLD)==s['original_spec_sha256']
    assert base.digest(XML)==s['canonical_xml_sha256']
    assert base.digest(DIR/'REFERENCE_DRY_FRICTION_V1_LAW.md')==s['law_sha256']
    assert s['dt_s']==.002 and s['frictionloss_Nm']==.052
    assert [r['id'] for r in s['slots']]==['hold','slip','arm']
    assert [r['steps'] for r in s['slots']]==[200,200,50]
    assert sum(r['steps'] for r in s['slots'])==s['declared_steps_per_engine']==450
    assert s['slots'][0]['parity_bounds']==s['slots'][1]['parity_bounds']==dict(angle_rad=.00005,angular_velocity_rad_s=.0005)
    assert s['slots'][2]['parity_bounds']==old['cases'][4]['parity_bounds']
    return s,old


def box_impulse(mass,vfree,limit):
    """Independent physical-law oracle, not an engine/trajectory integrator."""
    W=np.linalg.inv(mass);n=len(vfree);best=None
    assert n in (1,2,6) and np.linalg.eigvalsh(mass).min()>0
    for states in itertools.product(range(3),repeat=n):
        p=np.array([0. if st==0 else (-limit[i] if st==1 else limit[i]) for i,st in enumerate(states)])
        free=[i for i,st in enumerate(states) if st==0 and limit[i]>0]
        if any(limit[i]==0 and states[i]!=0 for i in range(n)):continue
        fixed=[i for i,st in enumerate(states) if st!=0]
        if free:
            rhs=-vfree[free]-W[np.ix_(free,fixed)]@p[fixed]
            p[free]=np.linalg.solve(W[np.ix_(free,free)],rhs)
        if any(p[i]<=-limit[i] or p[i]>=limit[i] for i in free):continue
        if np.any(np.abs(p)>limit) or not np.isfinite(p).all():continue
        velocity=vfree+W@p
        tol=512*EPS*max(1e-12,np.max(np.abs(vfree))+np.linalg.norm(W,np.inf)*np.max(np.abs(p)))
        violation=max([abs(velocity[i]) if st==0 else max(0.,-velocity[i]) if st==1 else max(0.,velocity[i]) for i,st in enumerate(states) if limit[i]>0] or [0.])
        if violation>tol:continue
        objective=.5*p@W@p+vfree@p
        if best is None or objective<best[0]:best=(objective,p,velocity)
    if best is None:raise RuntimeError('independent law oracle has no feasible KKT face; STOP no retry')
    return best[2]


def setup(s,old,slot):
    c=copy.deepcopy(old['cases'][4] if slot['id']=='arm' else old['cases'][3])
    if slot['id']!='arm':c['q0_rad']=slot['q0_rad']
    root=ET.fromstring(base.model_xml(old,c))
    joints=root.findall('.//joint');assert len(joints)==(6 if slot['id']=='arm' else 1)
    for joint in joints:joint.set('frictionloss',str(s['frictionloss_Nm']))
    xml=ET.tostring(root,encoding='unicode')+'\n'
    m=mj.MjModel.from_xml_string(xml);d=mj.MjData(m)
    d.qpos[:]=c['q0_rad'] if slot['id']=='arm' else [slot['q0_rad']]
    d.qvel[:]=0
    d.qfrc_applied[:]=c['command_Nm'] if slot['id']=='arm' else 0
    assert np.max(np.abs(m.dof_frictionloss-.052))<1e-15
    assert np.max(np.abs(m.dof_solref-np.array(s['mujoco_solref_friction'])))<1e-15
    assert np.max(np.abs(m.dof_solimp-np.array(s['mujoco_solimp_friction'])))<1e-15
    assert m.opt.timestep==s['dt_s']
    links=old['robot']['links'] if slot['id']=='arm' else [old['hinge']]
    props=[]
    for i,link in enumerate(links,1):
        R=base.qrot(m.body_iquat[i]);I=R@np.diag(m.body_inertia[i])@R.T
        errors=dict(mass_kg=abs(m.body_mass[i]-link['mass_kg']),com_m=float(np.max(np.abs(m.body_ipos[i]-link['com_m']))),tensor_kg_m2=float(np.max(np.abs(I-np.array(link['tensor_kg_m2'])))))
        assert max(errors.values())<1e-12
        props.append(errors)
    if slot['id']=='arm':
        assert np.max(np.abs(m.dof_armature-.028))<1e-15
        assert np.max(np.abs(m.dof_damping-3.331))<1e-15
        assert np.max(np.abs(m.jnt_range-old['robot']['limits_rad']))<1e-14
    else:assert np.max(np.abs(m.dof_armature))+np.max(np.abs(m.dof_damping))==0
    return xml,m,d,props


def hinge_constants(old):
    h=old['hinge'];l=-h['com_m'][2]
    return h['tensor_kg_m2'][1][1]+h['mass_kg']*l*l,h['mass_kg']*9.81*l


def hybrid_hinge(old,slot,t,F):
    J,k=hinge_constants(old);q0=slot['q0_rad']
    if abs(k*math.sin(q0))<=F:return np.full_like(t,q0),np.zeros_like(t),dict(nfev=0,mode='analytic hold')
    direction=-math.copysign(1.,k*math.sin(q0))
    def ode(time,y):return [y[1],(-k*math.sin(y[0])-F*direction)/J]
    def stop(time,y):return y[1]
    stop.terminal=True;stop.direction=-direction
    sol=solve_ivp(ode,[0,t[-1]],[q0,0],events=stop,dense_output=True,method='DOP853',rtol=1e-12,atol=1e-13)
    assert sol.success
    endpoint=sol.t[-1];values=sol.sol(np.minimum(t,endpoint))
    if len(sol.t_events[0]):
        qstop=sol.y_events[0][0][0]
        assert abs(k*math.sin(qstop))<=F,'unexpected hybrid restart; preserve and STOP'
        values[0,t>=endpoint]=qstop;values[1,t>=endpoint]=0
    return values[0],values[1],dict(nfev=sol.nfev,mode='hybrid slip/deceleration/hold',stop_time_s=float(endpoint) if len(sol.t_events[0]) else None)


def observe(d,slot,k):
    return dict(slot=slot['id'],step=k,q=d.qpos.tolist(),dq=d.qvel.tolist(),
        friction_torque_Nm=d.qfrc_constraint.tolist(),contacts=int(d.ncon),constraint_types=d.efc_type.tolist())


def reference_run(s,old,slot,out):
    xml,m,d,props=setup(s,old,slot);dt=s['dt_s'];n=m.nv
    mj.mj_forward(m,d)
    initial_mass=np.zeros((n,n));mj.mj_fullM(m,d,initial_mass)
    if slot['id']=='arm':
        physical,gravity,_=base.physical_robot(old,d.qpos,d.qvel)
        initial=dict(initial_mass_error_kg_m2=float(np.max(np.abs(initial_mass-physical))),initial_gravity_bias_error_Nm=float(np.max(np.abs(d.qfrc_bias-gravity))))
    else:initial={}
    rows=[observe(d,slot,0)]
    with (out/f"mujoco-{slot['id']}.jsonl").open('x') as f:
        f.write(json.dumps(rows[0],allow_nan=False)+'\n')
        for k in range(slot['steps']):
            pre=d.qvel.copy();qpre=d.qpos.copy()
            motor=d.qfrc_applied+d.qfrc_passive
            if slot['id']=='arm':
                expected=np.array(old['cases'][4]['command_Nm'])-3.331*pre
                assert np.max(np.abs(motor-expected))<1e-12 and np.max(np.abs(expected))<2.94
                physical=base.physical_robot(old,qpre,pre)[0]
            else:physical=np.array([[hinge_constants(old)[0]]])
            bias=d.qfrc_bias.copy();tau=d.qfrc_constraint.copy()
            predicted=pre+dt*d.qacc
            ideal=box_impulse(physical,pre+np.linalg.solve(physical,motor-bias)*dt,np.full(n,dt*.052)) if slot['id']=='arm' else None
            snapshot=dict(pre_q=qpre.tolist(),pre_dq=pre.tolist(),actual_motor_Nm=motor.tolist(),bias_Nm=bias.tolist(),friction_torque_Nm=tau.tolist(),qacc=d.qacc.tolist())
            if ideal is not None:snapshot['ideal_post_kick_dq']=ideal.tolist()
            mj.mj_step(m,d)
            assert np.max(np.abs(d.qvel-predicted))<1e-10,'reference step vs recorded acceleration instrumentation mismatch'
            mj.mj_forward(m,d)
            assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
            row=observe(d,slot,k+1);row['pre']=snapshot
            if slot['id']=='arm':row['applied_motor_Nm']=motor.tolist()
            rows.append(row);f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
    warnings={str(i):int(w.number) for i,w in enumerate(d.warning) if w.number}
    return rows,dict(properties=props,warnings=warnings,**initial)


def grade(s,old,slot,rust,ref,checks):
    dt=s['dt_s'];F=.052;t=np.arange(len(ref))*dt
    q=np.array([r['q'] for r in ref]);v=np.array([r['dq'] for r in ref]);tau=np.array([r['friction_torque_Nm'] for r in ref])
    metrics=dict(friction_force_excess_Nm=float(max(0.,np.max(np.abs(tau))-F)))
    checks['max_positive_passive_power_W']=float(max(0.,np.max(np.sum(tau*v,axis=1))))
    checks['passive_power_roundoff_bound_W']=float(512*EPS*max(1e-12,np.max(np.sum(np.abs(tau*v),axis=1))))
    if slot['id']=='hold':
        metrics.update(angle_drift_rad=float(np.max(np.abs(q-slot['q0_rad']))),rate_rad_s=float(np.max(np.abs(v))))
    elif slot['id']=='slip':
        qa,va,ode=hybrid_hinge(old,slot,t,F);checks['independent_hybrid_ode']=ode
        J,k=hinge_constants(old);energy=.5*J*v[:,0]**2+k*(1-np.cos(q[:,0]));travel=np.concatenate(([0.],np.cumsum(np.abs(np.diff(q[:,0])))))
        clear=[abs(row['pre']['friction_torque_Nm'][0]+F*math.copysign(1.,row['pre']['pre_dq'][0])) for row in ref[1:] if abs(row['pre']['pre_dq'][0])>=slot['clear_slip_rate_rad_s']]
        metrics.update(angle_rad=float(np.max(np.abs(q[:,0]-qa))),angular_velocity_rad_s=float(np.max(np.abs(v[:,0]-va))),relative_energy_work=float(np.max(np.abs(energy-energy[0]+F*travel))/energy[0]),sliding_force_error_Nm=float(max(clear or [F])))
        checks['negative_slip_observed']=bool(np.min(v)<-.02)
        checks['deceleration_from_peak_rad_s']=float(np.max(np.abs(v))-abs(v[-1,0]))
    else:
        metrics.update({k:checks[k] for k in ['initial_mass_error_kg_m2','initial_gravity_bias_error_Nm']})
        energies=np.array([base.physical_robot(old,a,b)[2] for a,b in zip(q,v)])
        power=v@np.array(old['cases'][4]['command_Nm'])-3.331*np.sum(v*v,axis=1)+np.sum(tau*v,axis=1)
        work=np.concatenate(([0.],np.cumsum(.5*(power[1:]+power[:-1])*dt)))
        metrics['energy_work_error_J']=float(np.max(np.abs(energies-energies[0]-work)))
        metrics['ideal_one_step_rate_error_rad_s']=float(max(np.max(np.abs(np.array(row['dq'])-row['pre']['ideal_post_kick_dq'])) for row in ref[1:]))
        checks['minimum_joint_limit_margin_rad']=float(min(np.min(q-np.array(old['robot']['limits_rad'])[:,0]),np.min(np.array(old['robot']['limits_rad'])[:,1]-q)))
        checks['minimum_proxy_clearance_m']=float(min(base.robot_proxy_clearance(old,a) for a in q))
        checks['rust_minimum_proxy_clearance_m']=float(min(base.robot_proxy_clearance(old,r['q']) for r in rust))
    no_other=all(row['contacts']==0 and all(t==int(mj.mjtConstraint.mjCNSTR_FRICTION_DOF) for t in row['constraint_types']) for row in ref)
    adequate=base.bound(metrics,slot['adequacy_bounds']) and no_other and not checks['warnings'] and checks['max_positive_passive_power_W']<=checks['passive_power_roundoff_bound_W']
    if slot['id']=='slip':adequate &= checks['negative_slip_observed'] and checks['deceleration_from_peak_rad_s']>=slot['minimum_deceleration_rad_s']
    if slot['id']=='arm':adequate &= checks['minimum_joint_limit_margin_rad']>1e-6 and checks['minimum_proxy_clearance_m']>1e-5
    r_q=np.array([r['q'] for r in rust]);r_v=np.array([r['dq'] for r in rust])
    errors=dict(angle_rad=float(np.max(np.abs(r_q-q))),angular_velocity_rad_s=float(np.max(np.abs(r_v-v))))
    if slot['id']=='arm':errors['applied_torque_Nm']=float(max(np.max(np.abs(np.array(r['applied_motor_Nm'])-m['applied_motor_Nm'])) for r,m in zip(rust[1:],ref[1:])))
    return dict(slot=slot['id'],reference_adequacy='adequate' if adequate else 'unsuitable',rust_parity='not assessable' if not adequate else 'pass' if base.bound(errors,slot['parity_bounds']) else 'fail',adequacy_errors=metrics,adequacy_bounds=slot['adequacy_bounds'],parity_errors=errors,parity_bounds=slot['parity_bounds'],independent_checks=checks,rust_steps=slot['steps'],mujoco_steps=slot['steps'],warning='NO contact/friction interaction or hardware-force certification. Engine NOT fully qualified; original grasp-slip RED preserved.')


def pure(s,old):
    v=box_impulse(np.array([[2.,1.],[1.,2.]]),np.array([.1,0.]),np.array([1.,1.]))
    assert np.max(np.abs(v))<1e-15
    for sign in [-1,1]:
        assert abs(box_impulse(np.array([[1.]]),np.array([sign*.04]),np.array([.052]))[0])<1e-15
        assert abs(box_impulse(np.array([[1.]]),np.array([sign*.06]),np.array([.052]))[0]-sign*.008)<1e-15
    q,v,o=hybrid_hinge(old,s['slots'][0],np.array([0.,.4]),.052)
    assert np.max(np.abs(q-.3))==0 and np.max(np.abs(v))==0 and o['nfev']==0
    assert not base.bound({'angle_rad':.00006},s['slots'][0]['parity_bounds'])
    print('PURE PASS: independent coupled box law, threshold/sign/hold; ZERO engine integration')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['pure','prepare','run']);p.add_argument('--out',type=Path);p.add_argument('--binary',type=Path);p.add_argument('--binary-sha256');a=p.parse_args()
    s,old=load()
    if a.mode=='pure':pure(s,old);return
    a.out.mkdir(parents=True,exist_ok=True)
    if a.mode=='prepare':
        setups=[]
        for slot in s['slots']:
            xml,m,d,props=setup(s,old,slot)
            with (a.out/f"{slot['id']}.xml").open('x') as f:f.write(xml)
            setups.append(dict(slot=slot['id'],nq=m.nq,nv=m.nv,properties=props,frictionloss_Nm=m.dof_frictionloss.tolist(),solref=m.dof_solref.tolist(),solimp=m.dof_solimp.tolist()))
        base.save(a.out/'setup.json',dict(versions=base.pins(),spec_sha256=base.digest(SPEC),setups=setups,integration_steps=0,forward_calls=0))
        print('PREPARE PASS: three explicit friction fixtures, unchanged soft defaults; ZERO forward/integration');return
    assert base.digest(a.binary)==a.binary_sha256
    packet=OUTROOT/'dry-friction-001-build/n6-zero-friction-final.json'
    assert base.digest(packet)=='5c1699d990ec91bcceca139b1d587e1b7a3ab6f685d022b287cb9a1a4f6b756f'
    assert mj.__version__==s['mujoco_version']
    base.save(a.out/'STARTED.json',dict(status='started',spec_sha256=base.digest(SPEC),original_spec_sha256=base.digest(OLD),binary=str(a.binary),binary_sha256=a.binary_sha256,versions=base.pins(),n6_zero_friction_packet_sha256=base.digest(packet),source_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),rust_steps=450,mujoco_steps=450,other_case_steps=0,warmup_steps=0))
    begun=time.monotonic();results=[]
    try:
        command=[str(a.binary),'--exact','pile::reference_dry_friction::reference_dry_friction_paired','--ignored','--nocapture','--test-threads=1']
        base.save(a.out/'native-command.json',command)
        env=dict(os.environ,DRY_ORIGINAL_SPEC=str(OLD),DRY_SPEC=str(SPEC),DRY_OUTPUT=str(a.out/'rust-states.jsonl'),DRY_ROBOT_XML=str(XML))
        with (a.out/'native-command.log').open('x') as f:subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)
        raw=[json.loads(line) for line in (a.out/'rust-states.jsonl').read_text().splitlines()]
        for slot in s['slots']:
            rust=[r for r in raw if r['slot']==slot['id'] and 'step' in r]
            assert [r['step'] for r in rust]==list(range(slot['steps']+1))
            ref,checks=reference_run(s,old,slot,a.out)
            result=grade(s,old,slot,rust,ref,checks);results.append(result);base.save(a.out/f"outcome-{slot['id']}.json",result)
            print(f"{slot['id']}: reference={result['reference_adequacy']}, Rust={result['rust_parity']}",flush=True)
        base.save(a.out/'COMPLETE.json',dict(status='complete',elapsed_s=time.monotonic()-begun,slots=results,rust_steps=450,mujoco_steps=450,other_case_steps=0,warning='Original grasp-slip RED preserved; engine NOT fully qualified. No contact/grasp/dry-friction interaction authority or production adoption.'))
    except BaseException:
        base.save(a.out/'STOPPED.json',dict(status='stopped_no_retry',completed_outcomes=results,error=traceback.format_exc(),elapsed_s=time.monotonic()-begun));raise

if __name__=='__main__':main()
