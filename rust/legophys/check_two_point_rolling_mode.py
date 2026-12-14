"""Finite algebraic check of the observed two-point rolling/twisting mode.

Original normals, cones and affine momentum responses only. Both actual points
are loaded and linearly sticking; shared angular motion is along their witness
line. Nonzero torsional velocity therefore requires original saturated twisting,
not artificially held-zero spin. Checks BOTH possible spin signs once, not a
parameter grid or trajectory/solver-quality change.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from analyze_mixed_transition import decode,constraint,cones


def run(path,output):
    p=decode(json.loads(path.read_text()))
    assert p['pile_rows']==0 and len(p['rows'])==3
    rows=p['rows'];body=p['bodies'][rows[0]['slot'][1]]
    h=[];r=[]
    for row in rows:
        a,b=constraint(row,body);h.append(a);r.append(b)
    assert rows[0]['approach_speed'][0]>0
    assert rows[1]['approach_speed'][0]==rows[2]['approach_speed'][0]==0
    assert np.array_equal(rows[1]['normal'],rows[2]['normal'])
    assert np.array_equal(rows[1]['angular'],rows[2]['angular'])
    assert np.array_equal(rows[1]['spin_response'],rows[2]['spin_response'])
    normal=rows[1]['normal']
    axis=rows[2]['arm']-rows[1]['arm'];axis/=np.linalg.norm(axis)
    axial=float(normal@axis)
    tangent=axis-normal*axial;tangent/=np.linalg.norm(tangent)
    old_u=np.array(body['velocity']+body['spin']+p['dq'])
    free=old_u.copy()
    for rr,row in zip(r,rows):
        free-=rr@np.r_[row['impulse'],row['torque']]
    hlin=np.vstack([rows[0]['normal']@h[0][:3],h[1][:3],h[2][:3]])
    bias=np.r_[rows[0]['approach_speed'][0],np.zeros(6)]
    checks=[]
    for sign in (-1,1):
        torque_per_load=-sign*(.5*tangent+5*np.sign(axial)*normal)
        response=np.column_stack([r[0][:,:3]@rows[0]['normal'],
            r[1][:,:3]+np.outer(r[1][:,3:]@torque_per_load,normal),
            r[2][:,:3]+np.outer(r[2][:,3:]@torque_per_load,normal)])
        k=hlin@response
        row_scale=np.linalg.norm(k,axis=1);col_scale=np.linalg.norm(k/row_scale[:,None],axis=0)
        z=np.linalg.solve(k/row_scale[:,None]/col_scale[None,:],-(hlin@free+bias)/row_scale)/col_scale
        u=free+response@z
        la=normal@z[1:4];lb=normal@z[4:7]
        ca=cones(rows[1],np.r_[z[1:4],torque_per_load*la])
        cb=cones(rows[2],np.r_[z[4:7],torque_per_load*lb])
        spin=(h[1]@u)[3:]
        actual_sign=float(axis@spin)
        checks.append(dict(spin_sign=sign,normalized_condition=float(np.linalg.cond(k/row_scale[:,None]/col_scale[None,:])),
            max_original_linear_velocity_error=float(np.max(np.abs(hlin@u+bias))),
            speculative_load=float(z[0]),actual_cones=[ca,cb],relative_spin=spin.tolist(),
            rolling_axis_speed=actual_sign,relative_torsion=float(normal@spin),
            loaded_mode_cone_and_sign_accepted=bool(z[0]>=0 and actual_sign*sign>0
                and all(c['load']>=0 and c['tangent_excess']<=0 for c in (ca,cb))),
            linear_impulses=z.tolist(),torque_per_load=torque_per_load.tolist()))
    result=dict(source=str(path),witness_line_axis=axis.tolist(),normal_dot_witness_axis=axial,
                mode_checks=checks,native_original_first_sweep_checked=False,
                scope='two finite declared loaded/linear-sticking/rolling+twisting signs; no global regime or task-success claim')
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('packet',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.packet,a.output)
