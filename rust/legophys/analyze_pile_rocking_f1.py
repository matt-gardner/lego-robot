#!/usr/bin/env python3
"""Read-only F1 producing-layer arithmetic/geometry audit. ZERO engine imports."""
import argparse
import collections
import json
from pathlib import Path
import numpy as np

def rotation(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--trace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    with a.trace.open() as f:
        initial=json.loads(next(f));props=initial['properties'];mass=props['mass_kg'];I=np.array(props['tensor_kg_m2'])
        previous=initial;counts=collections.Counter();normals=set();point_sets=set();events=[];energy=[];closure=[]
        for line in f:
            row=json.loads(line);v0=np.array(previous['velocity'][:3]);omega0=np.array(previous['velocity'][3:]);v1=np.array(row['velocity'][:3]);omega1=np.array(row['velocity'][3:])
            R=rotation(previous['pose'][3:]);Iw=R@I@R.T;ledger=row['ledger'];gravity=np.sum([g['impulse_world_ns'] for g in ledger['gravity']],axis=0)
            pairs=ledger['pairs'];impulse=np.sum([p['impulse_on_b_world_ns'] for p in pairs],axis=0) if pairs else np.zeros(3)
            moment=np.sum([p['moment_on_b_about_reference_world_nms'] for p in pairs],axis=0) if pairs else np.zeros(3)
            free=v0+gravity/mass
            kinetic_free=.5*mass*free@free+.5*omega0@Iw@omega0
            kinetic_after=.5*mass*v1@v1+.5*omega1@Iw@omega1
            displacement=sum(c['com_translation_world_m'][2] for c in ledger['pose_corrections'] if c['endpoint']['body_id']==1)
            pos_energy=mass*9.81*displacement
            err_v=float(np.max(np.abs(v1-free-impulse/mass)));err_w=float(np.max(np.abs(omega1-omega0-np.linalg.solve(Iw,moment))))
            closure.append((err_v,err_w))
            if row['tick']>2500:
                rows=row['cached_preintegration_contacts'];eligible=[r for r in rows if r['solver_eligible']]
                counts[len(eligible)]+=1;normals.update(tuple(r['normal_body1']) for r in rows)
                point_sets.add(tuple(sorted(tuple(r['point_body2_m']) for r in rows)))
                energy.append((kinetic_after-kinetic_free,pos_energy))
                if np.linalg.norm(omega0)<1e-4 and np.linalg.norm(omega1)>.1:
                    old={tuple(r['point_body2_m']):r for r in previous['cached_preintegration_contacts']}
                    shed=[]
                    for r in rows:
                        prior=old.get(tuple(r['point_body2_m']))
                        if prior and prior['solver_eligible'] and not r['solver_eligible'] and prior['solver_impulse_world_ns'][2]>0:
                            shed.append(dict(point_body_m=r['point_body2_m'],previous_gap_m=prior['signed_gap_m'],new_gap_m=r['signed_gap_m'],previous_load_Ns=prior['solver_impulse_world_ns'][2]))
                    # Actual reference-plane intersections along incident polygon
                    # edges, absent from the vertex-only manifold.
                    crossings=[]
                    for u,v in zip(rows,rows[1:]+rows[:1]):
                        ga,gb=u['signed_gap_m'],v['signed_gap_m']
                        if ga*gb<0:
                            t=ga/(ga-gb);point=np.array(u['point_body2_m'])+(np.array(v['point_body2_m'])-u['point_body2_m'])*t
                            crossings.append(point.tolist())
                    events.append(dict(tick=row['tick'],pre_spin_rad_s=float(np.linalg.norm(omega0)),post_spin_rad_s=float(np.linalg.norm(omega1)),eligible=len(eligible),
                        previous_pose_correction_m=sum(c['com_translation_world_m'][2] for c in previous['ledger']['pose_corrections'] if c['endpoint']['body_id']==1),
                        shed_load_bearing_points=shed,true_face_plane_crossings_absent_from_manifold=crossings))
            previous=row
    result=dict(status='READ_ONLY_ANALYSIS',engine_imports=0,new_engine_steps=0,last500=dict(eligible_contact_counts=dict(counts),normal_sets=list(normals),incident_vertex_sets=len(point_sets),
        number_rest_to_rock_events=len(events),contact_kinetic_change_min_max_J=[float(min(x[0] for x in energy)),float(max(x[0] for x in energy))],
        total_contact_kinetic_change_J=float(sum(x[0] for x in energy)),total_pure_position_correction_potential_J=float(sum(x[1] for x in energy))),
        max_velocity_closure_m_s=max(x[0] for x in closure),max_spin_closure_rad_s=max(x[1] for x in closure),examples=events[-4:],
        interpretation='Normals and incident face vertices persist; translation-only correction lifts load-bearing corners past unchanged5um eligibility, leaving only an edge despite missing true face/reference-plane intersection endpoints. Contact impulse work and positional work separately audited; not hardware-force certification. Candidate producing-manifold completion requires PURE RED before fix and physical validation.')
    with a.out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
