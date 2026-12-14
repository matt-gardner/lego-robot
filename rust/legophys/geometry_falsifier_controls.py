"""Frozen independent analytic operands and boundary mutations; NEVER solve forces.

Manufactured expected roots verify the test input only. They are never supplied
as initializers or arguments to the finite native mode factory.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
from response_scaled_solve import FrozenProblem

A=np.array([[.02*(i+1)/(j+1)+(.03 if j==i else 0.) for j in range(6)] for i in range(3)])
J0=np.array([[.015*(i+1)*(j+1)+(.04 if j==i+3 else 0.) for j in range(6)] for i in range(3)])
v=np.array([1.,-1.,1.,-1.,1.,-1.])
W=np.diag([.3,.4,.5,.6,.7,.8])+.01*np.outer(v,v)
INERTIA=np.diag([.7,.9,1.1])


def encoded(values):
    return ['f64:'+struct.pack('>d',float(x)).hex() for x in np.asarray(values).ravel(order='F')]


def decoded(values,shape=None):
    a=np.array([struct.unpack('>d',bytes.fromhex(x[4:]))[0] for x in values])
    return a.reshape(shape,order='F') if shape else a


def cross(r):
    x,y,z=r
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def point_fields(r,jaw):
    angular=A if jaw else np.zeros((3,6))
    jac=J0-cross(r)@A if jaw else np.zeros((3,6))
    return dict(arm=encoded(r),angular=encoded(angular),jac=encoded(jac),
        response=encoded(jac@W),spin_response=encoded(angular@W),
        k=encoded(.8*np.eye(3)-cross(r)@INERTIA@cross(r)+jac@W@jac.T))


def response(row):
    b=np.zeros((12,6));r=decoded(row['arm'])
    b[:3,:3]=.8*np.eye(3);b[3:6,:3]=INERTIA@cross(r);b[3:6,3:]=INERTIA
    b[6:,:3]=-decoded(row['response'],(3,6)).T
    b[6:,3:]=-decoded(row['spin_response'],(3,6)).T
    return b


def make(name,*,speed=.7,h=.02,rs=None,dq=None,stale=False,twist=0.):
    rs=np.zeros(3) if rs is None else np.array(rs,dtype=float)
    dq=np.zeros(6) if dq is None else np.array(dq,dtype=float)
    n=np.array([0.,0.,1.]);rw=rs+np.array([7.,0.,h]);rsp=np.array([0.,np.sign(speed)*3.,0.])
    spin=np.array([speed,0.,twist]);body_spin=A@dq+spin
    js=J0-cross(rs)@A;body_velocity=js@dq-np.cross(body_spin,rs)
    final=np.r_[body_velocity,body_spin,dq]
    relative_weak=body_velocity+np.cross(body_spin,rw)-(J0-cross(rw)@A)@dq
    slip=relative_weak-n*(n@relative_weak)
    roll=spin-n*(n@spin)
    loads=(6.,2.,4.)
    forces=[-n*loads[0],n*loads[1]-loads[1]*slip/np.linalg.norm(slip),n*loads[2]]
    torques=[np.zeros(3)]
    for load in loads[1:]:
        axial=-5.*load*np.sign(twist) if twist else 1.3*load/sum(loads[1:])
        torques.append(-.5*load*roll/np.linalg.norm(roll)+n*axial)
    approach=float(n@(body_velocity+np.cross(body_spin,rsp)))
    rows=[]
    for i,(r,load) in enumerate(zip((rsp,rw,rs),loads)):
        row=dict(slot=[4 if i==0 else 5,1,0,i],normal=encoded(-n if i==0 else n),
            approach_speed=encoded([approach if i==0 else 0.]),gap=encoded([.006 if i==0 else 0.]),
            impulse=encoded([0.,0.,0.]),torque=encoded([0.,0.,0.]))
        row.update(point_fields(r,i>0))
        if stale:
            row['impulse']=encoded(-.13*n if i==0 else [.11,-.07,.09])
            row['torque']=encoded([0.,0.,0.] if i==0 else [.03,-.02,.01])
        rows.append(row)
    free=final.copy()
    for row,p,t in zip(rows,forces,torques):free-=response(row)@np.r_[p,t]
    current=free.copy()
    for row in rows:current+=response(row)@np.r_[decoded(row['impulse']),decoded(row['torque'])]
    static=dict(velocity=encoded(np.zeros(3)),spin=encoded(np.zeros(3)),
                inverse_mass=encoded([0.]),inverse_inertia=encoded(np.zeros((3,3))))
    body=dict(velocity=encoded(current[:3]),spin=encoded(current[3:6]),
              inverse_mass=encoded([.8]),inverse_inertia=encoded(INERTIA))
    packet=dict(schema='legophys-target52-linearized-constraints-v1',pick_step=None,
        label='independent manufactured '+name,stage='analytic_falsifier',pile_rows=0,rows=rows,
        bodies=[static,body],dq=encoded(current[6:]),residual=None,
        matrix_storage='column_major',units='native reference mass, mm, s',runtime_snapshot=False)
    impulses=np.r_[loads[0],forces[1],torques[1],forces[2],torques[2]]
    problem=FrozenProblem(packet);raw=problem.raw_norm(problem.value(impulses))
    cone,bound,_=problem.cone_check(impulses)
    affine=float(np.max(np.abs(problem.free+problem.b@impulses-final)))
    expected=dict(verification_only_not_solver_seed=True,impulses=encoded(impulses),
        generalized_velocity=encoded(final),original_map_norm=raw,cone_excess=cone,
        cone_roundoff_bound=bound,affine_error=affine,original_map_evaluations=1,
        force_candidate_solves=0,native_sweeps=0,positive_original_approach_speed=approach,
        construction_passed=approach>0. and raw<=1e-10 and cone<=bound and affine<=1e-10)
    return packet,expected


def rotate(packet):
    out=copy.deepcopy(packet);r=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
    for result,source in zip(out['bodies'],packet['bodies']):
        for key in ('velocity','spin'):result[key]=encoded(r@decoded(source[key]))
        result['inverse_inertia']=encoded(r@decoded(source['inverse_inertia'],(3,3))@r.T)
    for result,source in zip(out['rows'],packet['rows']):
        for key in ('normal','arm','impulse','torque'):result[key]=encoded(r@decoded(source[key]))
        for key in ('jac','angular','response','spin_response'):
            result[key]=encoded(r@decoded(source[key],(3,6)))
        result['k']=encoded(r@decoded(source['k'],(3,3))@r.T)
    out['rows']=[out['rows'][i] for i in (2,0,1)]
    out['label']='independent manufactured properrotation_permutation'
    return out


def boundaries(base):
    values={}
    for name,d in (('exact_dt_zero',[0.,0.,7.]),('exact_dn_zero',[7.,0.,0.]),
                   ('unresolved_dn',[7.,0.,32.*np.finfo(float).eps*7.])):
        p=copy.deepcopy(base);p['rows'][1].update(point_fields(np.array(d),True));values[name]=(p,True)
    p=copy.deepcopy(base);m=decoded(p['rows'][1]['jac'],(3,6));m[0,0]+=1e-5
    p['rows'][1]['jac']=encoded(m);values['inconsistent_point_jacobian']=(p,True)
    p=copy.deepcopy(base)
    for row in p['rows'][1:]:row['normal']=encoded(decoded(row['normal'])*1.00001)
    values['nonunit_shared_normal']=(p,True)
    p=copy.deepcopy(base);n=decoded(p['rows'][1]['normal']);n[0]+=1e-4;p['rows'][1]['normal']=encoded(n)
    values['mismatched_normals']=(p,False)
    for field,name in (('angular','mismatched_angular'),('spin_response','mismatched_spin_response')):
        p=copy.deepcopy(base);m=decoded(p['rows'][1][field],(3,6));m[0,0]+=1e-4
        p['rows'][1][field]=encoded(m);values[name]=(p,False)
    p=copy.deepcopy(base);p['bodies'][1]['inverse_mass']=encoded([0.]);values['nondynamic_body']=(p,False)
    p=copy.deepcopy(base);p['rows'].append(copy.deepcopy(p['rows'][2]));values['extra_coupled_row']=(p,False)
    p=copy.deepcopy(base);p['rows'][1]['slot'][0]=4;values['different_actual_links']=(p,False)
    p=copy.deepcopy(base);p['rows'][0]['approach_speed']=encoded([0.]);values['no_speculative_row']=(p,False)
    return values


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cases=[];sources={};verification={}
    specs=(('positive_speed',{}),('negative_speed',dict(speed=-.7)),
           ('negative_offset',dict(h=-.02)),('properrotation_permutation',{}),
           ('stale_cache',dict(stale=True)),
           ('translated_nonzero_dq',dict(rs=[.4,-.3,.2],dq=.01*np.array([1.,-2.,3.,-4.,5.,-6.]))),
           ('positive_torsion_saturated',dict(twist=50.)),
           ('negative_torsion_saturated',dict(twist=-50.)))
    for name,kwargs in specs:
        packet,expected=make(name,**kwargs)
        if name=='properrotation_permutation':
            packet=rotate(sources['positive_speed'])
            # Rotated verification is for input audit only, never a search seed.
            r=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
            old=decoded(expected['generalized_velocity']);expected['generalized_velocity']=encoded(np.r_[r@old[:3],r@old[3:6],old[6:]])
            p=decoded(expected['impulses']);row_values=[(np.array([0.,0.,-p[0]]),np.zeros(3)),(p[1:4],p[4:7]),(p[7:10],p[10:13])]
            rotated=[]
            for i in (2,0,1):
                force,torque=row_values[i]
                rotated.extend([p[0]] if i==0 else np.r_[r@force,r@torque])
            expected['impulses']=encoded(rotated)
            problem=FrozenProblem(packet);known=decoded(expected['impulses'])
            expected['original_map_norm']=problem.raw_norm(problem.value(known))
            expected['original_map_evaluations']+=1
            expected['construction_passed']=expected['construction_passed'] and expected['original_map_norm']<=1e-10
        kind='law_rejection' if 'torsion_saturated' in name else 'positive'
        cases.append(dict(name=name,kind=kind,expected_structural=True,
                          expected_geometry_applicable=True,expected_mode_calls=14))
        sources[name]=packet;verification[name]=expected
    for name,(packet,structural) in boundaries(sources['positive_speed']).items():
        packet['label']='deliberate factory boundary '+name;sources[name]=packet
        cases.append(dict(name=name,kind='boundary',expected_structural=structural,
            expected_geometry_applicable=False,expected_mode_calls=2 if structural else 0))
    assert len(cases)==20
    for name,packet in sources.items():(a.output/(name+'-source.json')).write_text(json.dumps(packet,indent=2)+'\n')
    for name,value in verification.items():(a.output/(name+'-verification-only.json')).write_text(json.dumps(value,indent=2)+'\n')
    built=all(v['construction_passed'] for v in verification.values())
    population=dict(frozen_plan='GEOMETRY_FALSIFIER_PLAN.md@f33dcf8',cases=cases,
        independent_construction_passed=built,force_candidate_solves=0,native_sweeps=0,
        verification_map_evaluations=sum(v['original_map_evaluations'] for v in verification.values()),
        input_sha256={name:hashlib.sha256((a.output/(name+'-source.json')).read_bytes()).hexdigest() for name in sources})
    (a.output/'population.json').write_text(json.dumps(population,indent=2)+'\n')
    print(json.dumps({k:v for k,v in population.items() if k not in ('cases','input_sha256')},indent=2),flush=True)
    for name,value in verification.items():print(name,json.dumps(value),flush=True)
    if not built:raise SystemExit('BUILD_RED: independent original-law verification failed; no candidate execution')


if __name__=='__main__':main()
