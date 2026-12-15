#!/usr/bin/env python3
"""Actual 0.6.2 wheel: zero-step clipped geometry/admission/inertial checks."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from check_catalog_annular_runtime_v1 import manifest,sha

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native',type=Path,required=True);p.add_argument('--sha256',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert sha(a.native)==a.sha256 # BEFORE import/execution, actual SO identity
    import legophys,legophys._native as native
    assert legophys.__version__=='0.6.2' and Path(native.__file__).resolve()==a.native.resolve()
    root=Path('/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/simple-primitives-260')
    rows=[];pins={}
    for filename in ['basic-batch1-designs.json','candidate-shapes.json']:
        raw=(root/filename).read_bytes();import hashlib;pins[filename]=hashlib.sha256(raw).hexdigest()
        for pid,part in json.loads(raw).items():
            w=legophys.World.from_catalog_part(json.dumps(manifest(pid,part)),xyz=[0,0,.05])
            actual=w.body_mass_properties()[0];given=part['inertial']
            errors=dict(mass_kg=abs(actual['mass_kg']-given['mass_kg']),com_m=float(np.max(np.abs(np.array(actual['center_of_mass_m'])-given['center_of_mass_m']))),tensor_kg_m2=float(np.max(np.abs(np.array(actual['tensor_kg_m2'])-given['tensor_kg_m2']))))
            assert errors['mass_kg']<1e-15 and errors['com_m']<1e-15 and errors['tensor_kg_m2']<1e-20
            assert w.tick==0;rows.append(dict(part_id=pid,status='PASS_IMPORT',inertial_readback_roundoff=errors))
    inertial=dict(mass_kg=.00267,center_of_mass_m=[0,0,0],tensor_kg_m2=[[2e-8,1e-9,0],[1e-9,3e-8,0],[0,0,4e-8]])
    pose=dict(xyz=[0,0,0],quat=[1,0,0,0]);clip=[dict(normal=[0,0,1],offset_m=0)]
    tube=dict(kind='annular_tube',axis='+Z',pose=pose,outer_radius_m=.0032,inner_radius_m=.0024,half_length_m=.004,end_clip_planes=clip)
    t=manifest('clipped_tube',dict(shapes=[tube],inertial=inertial))
    box=dict(kind='box',pose=pose,half_extents_m=[.0001,.0001,.0001]);b=manifest('probe',dict(shapes=[box],inertial=inertial))
    def contacts(first,second,position):
        w=legophys.World.from_catalog_part(json.dumps(first),xyz=[0,0,.05]);w.add_catalog_part(json.dumps(second),position,[1,0,0,0]);assert w.tick==0
        return w.current_contacts_with_methods()
    removed=contacts(t,b,[.0028,0,.051]);assert not removed
    bore=contacts(t,b,[0,0,.049]);assert not bore
    cut=contacts(t,b,[.0028,0,.05005]);assert any(x[0:2]==(1,2) and abs(x[2]+.00005)<3e-8 and x[3]=='native-clipped-round-support' for x in cut)
    upper=copy.deepcopy(t);upper['shapes'][0]['end_clip_planes']=[dict(normal=[0,0,-1],offset_m=0)]
    two_clear=contacts(t,upper,[0,0,.051]);assert not two_clear
    two_hit=contacts(t,upper,[0,0,.04995]);assert any(x[0:2]==(1,2) and x[2]<0 for x in two_hit)
    solid=copy.deepcopy(t);solid['shapes'][0]=dict(kind='cylinder',pose=pose,radius_m=.0032,half_length_m=.004,end_clip_planes=clip)
    solid_hit=contacts(solid,b,[0,0,.05005]);assert any(x[0:2]==(1,2) and abs(x[2]+.00005)<3e-8 for x in solid_hit)
    rotated=copy.deepcopy(solid);rotated['shapes'][0]['pose']=dict(xyz=[.001,0,.002],quat=[2**-.5,2**-.5,0,0]);rotated['shapes'][0]['end_clip_planes']=[dict(normal=[0,0,1],offset_m=.0015)]
    # COM remains authoritative and inside the declared outer compound bounds.
    rotated['inertial']['center_of_mass_m']=[.001,0,.001]
    rotated_clear=contacts(rotated,b,[.001,0,.0525]);assert not rotated_clear
    rotated_hit=contacts(rotated,b,[.001,0,.05155]);assert any(x[0:2]==(1,2) and abs(x[2]+.00005)<3e-8 for x in rotated_hit)
    invalid=[]
    for planes in [[dict(normal=[0,0,0],offset_m=0)],[dict(normal=[0,0,1],offset_m=-.004)],clip*3]:
        bad=copy.deepcopy(t);bad['shapes'][0]['end_clip_planes']=planes
        try:legophys.World.from_catalog_part(json.dumps(bad))
        except ValueError as e:invalid.append(str(e))
        else:raise AssertionError('malformed/empty clip admitted')
    result=dict(status='PASS_RUNTIME_ZERO_STEP',version=legophys.__version__,native_sha256=a.sha256,steps=0,input_pins=pins,parts=rows,
        probes=dict(removed_volume=removed,bore=bore,cut_face=cut,both_clipped_clear=two_clear,both_clipped_contact=two_hit,solid_axis_contact=solid_hit,rotated_body_plane_clear=rotated_clear,rotated_body_plane_contact=rotated_hit),rejections=invalid,
        warning='Clipped solid/annular primitive and inertial component checks only, no drop/stack/collection adoption. Queries retain f32/GJK and finite annular search, not certified distances. Engine NOT fully qualified; original grasp-slip RED preserved.')
    with a.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
