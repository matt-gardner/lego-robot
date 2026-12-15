"""Current-law mode chart controls: false mode, row permutation, world rotation,
and a symmetric already-converged patch. Numeric constraints only; no World
snapshots, root-seeded solve, target selector or physical policy.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
from solve_mixed_active_chart import run
from analyze_mixed_transition import decode


def encoded(values):
    return ['f64:'+struct.pack('>d',float(v)).hex() for v in np.asarray(values).ravel(order='F')]


def rotate(packet):
    out=copy.deepcopy(packet);values=decode(packet)
    rotation=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
    for result,source in zip(out['bodies'],values['bodies']):
        for key in ('velocity','spin'):result[key]=encoded(rotation@source[key])
        inertia=np.asarray(source['inverse_inertia']).reshape((3,3),order='F')
        result['inverse_inertia']=encoded(rotation@inertia@rotation.T)
    for result,source in zip(out['rows'],values['rows']):
        for key in ('normal','arm','impulse','torque'):result[key]=encoded(rotation@source[key])
        for key in ('jac','response','angular','spin_response'):
            matrix=np.asarray(source[key]).reshape((3,6),order='F')
            result[key]=encoded(rotation@matrix)
        matrix=np.asarray(source['k']).reshape((3,3),order='F')
        result['k']=encoded(rotation@matrix@rotation.T)
    return out,rotation


def symmetric():
    zero=encoded([0.,0.,0.]);zero_jac=encoded(np.zeros((3,6)))
    static=dict(velocity=zero,spin=zero,inverse_mass=encoded([0.]),inverse_inertia=encoded(np.zeros((3,3))))
    body=dict(velocity=zero,spin=zero,inverse_mass=encoded([1.]),inverse_inertia=encoded(np.eye(3)))
    rows=[]
    for link,arm,normal,approach,impulse in (
        (4,[0.,0.,0.],[0.,1.,0.],3.,[0.,0.,0.]),
        (5,[-1.,0.,0.],[0.,-1.,0.],0.,[0.,-1.,0.]),
        (5,[1.,0.,0.],[0.,-1.,0.],0.,[0.,-1.,0.])):
        x,y,z=arm;cross=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
        rows.append(dict(slot=[link,1,0,len(rows)],approach_speed=encoded([approach]),
            gap=encoded([.006 if approach else 0.]),normal=encoded(normal),arm=encoded(arm),
            jac=zero_jac,response=zero_jac,angular=zero_jac,spin_response=zero_jac,
            k=encoded(np.eye(3)-cross@cross),impulse=encoded(impulse),torque=zero))
    return dict(schema='legophys-target52-linearized-constraints-v1',pick_step=None,
        label='synthetic symmetric affine no-op, not task geometry',stage='analytic_control',pile_rows=0,
        rows=rows,bodies=[static,body],dq=encoded(np.zeros(6)),residual=0.,
        matrix_storage='column_major',units='native reference mass, mm, s',runtime_snapshot=False)


def witness(packet,impulses,velocity,output,source_path):
    value=dict(schema='original-mixed-root-numeric-witness-v1',
        source_packet_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
        impulses=encoded(impulses),generalized_velocity=encoded(velocity),
        runtime_snapshot=False,native_first_sweep_verified=False)
    output.write_text(json.dumps(value,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('packet',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    original=json.loads(args.packet.read_text())
    permuted=copy.deepcopy(original);permuted['rows']=[permuted['rows'][i] for i in (2,0,1)]
    rotated,rotation=rotate(original)
    reports={};selected={}
    for name,packet in (('original',original),('permuted_all_rows',permuted),('rotated_world',rotated),('symmetric_noop',symmetric())):
        source=args.output/f'{name}-source.json';source.write_text(json.dumps(packet,indent=2)+'\n')
        result=run(source,args.output/f'{name}-report.json')
        assert result['total_residual_calls']<=256
        if name=='symmetric_noop':
            assert result['status']=='already_original_fixedpoint_unchanged'
            assert result['total_residual_calls']==0 and result['source_original_map_norm']==0
            values=decode(packet)
            impulses=[0.]+[0.,-1.,0.,0.,0.,0.]*2
            witness(packet,impulses,np.zeros(12),args.output/f'{name}-witness.json',source)
            reports[name]=dict(no_op=True,original_map_norm=0.,native_first_sweep_checked=False)
            continue
        assert result['original_law_candidate_accepted']
        index=result['selected_candidate'];candidate=result['candidates'][index]
        false=[c for i,c in enumerate(result['candidates']) if i!=index]
        assert len(false)==1 and not false[0]['candidate_accepted_by_original_map']
        witness(packet,candidate['trial_impulses'],candidate['trial_generalized_velocity'],
                args.output/f'{name}-witness.json',source)
        selected[name]=candidate
        reports[name]=dict(calls=result['total_residual_calls'],
            ranked_actual_rows=result['ranked_actual_rows'],selected_mode=candidate['mode_order_speculative_sliding_sticking'],
            original_map_norm=candidate['final_raw_per_row_native_norm_max'],
            false_mode_original_map_norm=false[0]['final_raw_per_row_native_norm_max'],
            false_mode_cone_excess=false[0]['cone_excess_roundoff'],native_first_sweep_checked=False)
    baseline=np.asarray(selected['original']['trial_generalized_velocity'])
    perm_error=float(np.max(np.abs(baseline-selected['permuted_all_rows']['trial_generalized_velocity'])))
    transformed=np.r_[rotation@baseline[:3],rotation@baseline[3:6],baseline[6:]]
    rotation_error=float(np.max(np.abs(transformed-selected['rotated_world']['trial_generalized_velocity'])))
    assert perm_error<1e-8 and rotation_error<1e-8
    summary=dict(cases=reports,permutation_velocity_error=perm_error,world_rotation_velocity_error=rotation_error,
        no_target_tick_root_seed_or_outcome_selector=True,total_call_ceiling_each_case=256,
        production_solver_enabled=False,native_first_sweep_checks_pending=True)
    (args.output/'controls.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('CONTROL_SUMMARY',json.dumps(summary,indent=2))


if __name__=='__main__':main()
