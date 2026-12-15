#!/usr/bin/env python3
"""Actual0.6.3 zero-step public arm+catalog API check. No pile/grasp probe."""
import argparse
import json
from pathlib import Path
import struct
import numpy as np
from check_catalog_annular_runtime_v1 import manifest,sha

def signature(w):
    values=list(w.joints())+list(w.joint_velocities())+[x for row in w.arm_poses() for x in row]+[x for row in w.arm_velocities() for x in row]
    return [struct.pack('>d',x).hex() for x in values]+[w.tick,w.time,w.dt]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native',type=Path,required=True);p.add_argument('--sha256',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert sha(a.native)==a.sha256 # actual binary preflight BEFORE import
    import legophys,legophys._native as native,legophys.mjcf_scene as decoder,mujoco as mj
    assert legophys.__version__=='0.6.3' and Path(native.__file__).resolve()==a.native.resolve()
    def forbidden(*args,**kwargs):raise AssertionError('MuJoCo dynamics forbidden')
    mj.mj_step=forbidden
    fixture=Path('/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1/arm-catalog-append-001/fixture')
    assets=Path('/mnt/dockyard/lego-robot-data/lego-canonical/piles/assets/robot-model/assets')
    parts={};pins={};root=Path('/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/simple-primitives-260')
    for name in ['basic-batch1-designs.json','candidate-shapes.json']:
        raw=(root/name).read_bytes();import hashlib;pins[name]=hashlib.sha256(raw).hexdigest();parts.update(json.loads(raw))
    outcomes=[]
    for xml,initial in [('arm-no-free.xml',0),('arm-with-placeholder.xml',1)]:
        w,names,radii,dt=decoder.load(fixture/xml,assets)
        assert len(w.poses())==len(names)==len(radii)==initial and w.tick==0 and dt==.0005
        sig=signature(w);oldprops=w.body_mass_properties();oldposes=w.poses();oldmapping=w.mapping();rows=[]
        for i,(pid,part) in enumerate(parts.items()):
            id=w.add_catalog_part(json.dumps(manifest(pid,part)),[.5+.1*i,.5,.5],[1,0,0,0])
            assert id==initial+i+1 and len(w.poses())==id
            actual=w.body_mass_properties()[-1];given=part['inertial']
            errors=dict(mass_kg=abs(actual['mass_kg']-given['mass_kg']),com_m=float(np.max(np.abs(np.array(actual['center_of_mass_m'])-given['center_of_mass_m']))),tensor_kg_m2=float(np.max(np.abs(np.array(actual['tensor_kg_m2'])-given['tensor_kg_m2']))))
            assert errors['mass_kg']<1e-15 and errors['com_m']<1e-15 and errors['tensor_kg_m2']<1e-20
            assert signature(w)==sig and w.body_mass_properties()[:initial]==oldprops and w.poses()[:initial]==oldposes
            assert w.mapping()['qpos_offsets']==oldmapping['qpos_offsets']
            rows.append(dict(part_id=pid,internal_id=id,pose_index=id-1,inertial_roundoff=errors))
        props=w.body_mass_properties();poses=w.poses();mapping=w.mapping()
        rejected=0
        for text,xyz in [('{}',[0,0,0]),(json.dumps(manifest('bad_pose',next(iter(parts.values())))),[float('nan'),0,0])]:
            try:w.add_catalog_part(text,xyz,[1,0,0,0])
            except ValueError:rejected+=1
            else:raise AssertionError('malformed append admitted')
            assert w.body_mass_properties()==props and w.poses()==poses and w.mapping()==mapping and signature(w)==sig
        w.control(w.joints());assert w.step(0)==0 and w.tick==0
        contacts=w.current_contacts();armcontacts=w.current_arm_contacts();depth=w.arm_depth()
        w.configure_settlement(1.,max_motion_m=1e-4);settlement=w.settlement(criterion='path');assert not settlement['settled']
        outcomes.append(dict(scene=xml,initial_mjcf_bodies=initial,appended=rows,atomic_rejections=rejected,
            robot_physics_unchanged_on_append=True,compiled_qpos_offsets_preserved=oldmapping['qpos_offsets'],native_only_tail_has_no_fake_qpos_slots=True,
            controls_and_zero_step_api=True,contacts=len(contacts),arm_contacts=len(armcontacts),arm_depth_m=depth,settled_at_zero_steps=False,native_steps=0))
    result=dict(status='PASS_ACTUAL_RUNTIME_ZERO_STEP',version=legophys.__version__,native_sha256=a.sha256,input_pins=pins,outcomes=outcomes,native_steps=0,mujoco_steps=0,
        warning='Interface/inertial/atomicity ONLY, not pile/arm/grasp dynamics qualification. KNOWN horizontal annular contact defect inherited from0.6.2 is NOT fixed here; urgent nextversion needed before trusting piles. Original grasp-slip RED preserved, collector pins untouched.')
    with a.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],version=result['version'],scenes=len(outcomes),appends_per_scene=len(parts),steps=0,native_sha256=a.sha256),indent=2))
if __name__=='__main__':main()
