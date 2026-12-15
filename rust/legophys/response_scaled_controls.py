"""Frozen analytic contact and derivative/coordinate controls, NOT root search.

Expected analytic roots are verification operands only; solvers start at the
separately specified current cached impulses/state. No physical dataset is made.
"""
import argparse
import copy
import json
from pathlib import Path
import struct
import numpy as np
from response_scaled_solve import FrozenProblem


def encoded(values):
    return ['f64:'+struct.pack('>d',float(v)).hex() for v in np.asarray(values).ravel(order='F')]


def analytic(name,free_v,free_w,expected_impulse,expected_torque,*,old=None,arm=None,spec=False):
    free_v=np.array(free_v,dtype=float);free_w=np.array(free_w,dtype=float)
    old=np.zeros(3) if old is None else np.array(old,dtype=float)
    arm=np.zeros(3) if arm is None else np.array(arm,dtype=float)
    n=np.array([0.,0.,1.]);zero=encoded(np.zeros(3));zero_jac=encoded(np.zeros((3,6)))
    x,y,z=arm;cross=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    row=dict(slot=[4,1,0,0],approach_speed=encoded([3. if spec else 0.]),
        gap=encoded([.006 if spec else 0.]),normal=encoded(n),arm=encoded(arm),
        jac=zero_jac,response=zero_jac,angular=zero_jac,spin_response=zero_jac,
        k=encoded(np.eye(3)-cross@cross),impulse=encoded(old),torque=zero)
    static=dict(velocity=zero,spin=zero,inverse_mass=encoded([0.]),inverse_inertia=encoded(np.zeros((3,3))))
    body=dict(velocity=encoded(free_v+old),spin=encoded(free_w+cross@old),
              inverse_mass=encoded([1.]),inverse_inertia=encoded(np.eye(3)))
    packet=dict(schema='legophys-target52-linearized-constraints-v1',pick_step=None,
        label='generic analytic '+name,stage='analytic_control',pile_rows=0,rows=[row],
        bodies=[static,body],dq=encoded(np.zeros(6)),residual=None,
        matrix_storage='column_major',units='native reference mass, mm, s',runtime_snapshot=False)
    p=np.asarray(expected_impulse,dtype=float);t=np.asarray(expected_torque,dtype=float)
    expected=np.array([n@p]) if spec else np.r_[p,t]
    velocity=np.r_[free_v+p,free_w+cross@p+t,np.zeros(6)]
    return packet,dict(impulses=expected.tolist(),generalized_velocity=velocity.tolist(),verification_only_not_solver_seed=True)


def analytic_cases():
    return {
        'analytic_normal_loaded':analytic('normal loaded',[0,0,-1],[0,0,0],[0,0,1],[0,0,0]),
        'analytic_separating_cached':analytic('separating cached',[0,0,1],[0,0,0],[0,0,0],[0,0,0],old=[0,0,.3]),
        'analytic_coulomb_slide':analytic('Coulomb sliding',[2,0,-1],[0,0,0],[-1,0,1],[0,0,0]),
        'analytic_angular_stick':analytic('angular sticking',[0,0,-1],[.1,.2,.3],[0,0,1],[-.1,-.2,-.3]),
        'analytic_angular_roll_twist':analytic('rolling twisting saturated',[0,0,-1],[2,0,10],[0,0,1],[-.5,0,-5]),
        'analytic_speculative_normal':analytic('speculative normal',[0,0,-4],[0,0,0],[0,0,1],[0,0,0],spec=True),
        'analytic_offcentre_stick':analytic('offcentre sticking',[0,0,-1],[0,1,0],[0,0,1],[0,0,0],arm=[1,0,0]),
    }


def prepare(original_dir,prelocal_dir,output):
    output.mkdir(parents=True,exist_ok=False)
    sources={name:json.loads((original_dir/(name+'-source.json')).read_text())
             for name in ('original','permuted_all_rows','rotated_world','symmetric_noop')}
    for name in ('baseline-1280-pre_local','normal_block-1280-pre_local'):
        sources[name]=json.loads((prelocal_dir/(name+'.json')).read_text())
    analytic_values=analytic_cases()
    sources.update({name:value[0] for name,value in analytic_values.items()})
    unit_reports={}
    for name,packet in sources.items():
        (output/(name+'-source.json')).write_text(json.dumps(packet,indent=2)+'\n')
        problem=FrozenProblem(packet);a_before=problem.a.copy()
        report={}
        if name in analytic_values:
            expected=analytic_values[name][1]
            p=np.array(expected['impulses']);f=problem.value(p)
            cone,roundoff,_=problem.cone_check(p)
            prediction=problem.sequential_sweep_norm(p)
            assert problem.raw_norm(f)<1e-12 and cone<=roundoff and prediction<1e-12,(name,f,cone,prediction)
            state=problem.free+problem.b@p
            error=float(np.max(np.abs(state-expected['generalized_velocity'])))
            assert error<1e-12
            (output/(name+'-analytic-verification.json')).write_text(json.dumps(expected,indent=2)+'\n')
            report.update(analytic_original_map_norm=problem.raw_norm(f),analytic_sequential_norm=prediction,
                          analytic_affine_error=error,analytic_root_not_a_search_seed=True)
        # ONE universal non-root math probe avoids known max/cap corner ties.
        # This is derivative verification only, never solver initialization.
        probe=problem.p0+.037*np.arange(1,len(problem.p0)+1)
        exact=problem.derivative(probe);numeric=np.empty_like(exact)
        for col in range(len(probe)):
            h=1e-5*(1+np.sqrt(abs(probe[col])))
            delta=np.eye(len(probe))[col]*h
            numeric[:,col]=(problem.value(probe+delta)-problem.value(probe-delta))/(2*h)
        error=float(np.linalg.norm(exact-numeric)/max(1.,np.linalg.norm(numeric)))
        assert error<1e-5,(name,error)
        _,_,_,basis=problem.basis()
        assert np.array_equal(problem.a,a_before),'coordinate scaling changed physical operator'
        report.update(jacobian_relative_error=error,derivative_probe_not_search_seed=True,
            derivative_value_evaluations=2*len(probe),analytical_derivative_evaluations=1,
            math_control_basis_factorizations=1,basis=basis,physical_operator_bit_unchanged=True)
        unit_reports[name]=report
    # Explicit strict inactive normal: original projection maps all six
    # impulse coordinates to zero, hence update Jacobian=-I, not disk interior.
    separating=FrozenProblem(analytic_values['analytic_separating_cached'][0])
    assert np.array_equal(separating.derivative(separating.p0),-np.eye(6))
    summary=dict(frozen_plan='RESPONSE_SCALED_SOLVE_PLAN.md@0323182',case_count=len(sources),
        same_six_plus_seven_analytic=True,root_search_executed=False,
        strict_inactive_normal_zero_cone_derivative_minus_identity=True,cases=unit_reports)
    (output/'math-controls.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='cases'},indent=2))
    print(json.dumps({name:dict(jacobian_relative_error=r['jacobian_relative_error'],
        coordinate_count=r['basis']['retained_coordinate_count'],positive_modes=r['basis']['positive_response_modes'])
        for name,r in unit_reports.items()},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--original-dir',type=Path,required=True)
    p.add_argument('--prelocal-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();prepare(a.original_dir,a.prelocal_dir,a.output)
