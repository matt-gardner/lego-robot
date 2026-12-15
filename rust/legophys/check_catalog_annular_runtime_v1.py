#!/usr/bin/env python3
"""Zero-step verification of actual shipped runtime, not a cfg(test) adapter."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def manifest(pid,part):
    inertial=part['inertial'];tensor=np.array(inertial['tensor_kg_m2'])
    diagonal,axes=np.linalg.eigh(tensor)
    if np.linalg.det(axes)<0:axes[:,0]*=-1
    return dict(schema='rust-catalog-part-v1',schema_version=1,part_id=pid,
        units=dict(length='m',mass='kg',inertia='kg*m^2'),
        frame=dict(up='+Z',handedness='right',metres_per_ldu=.0004,ldraw_to_body=[[1,0,0],[0,0,1],[0,-1,0]]),
        inertial=dict(mass_kg=inertial['mass_kg'],center_of_mass_m=inertial['center_of_mass_m'],
            principal_axes_wxyz=Rotation.from_matrix(axes).as_quat(scalar_first=True).tolist(),diagonal_kg_m2=diagonal.tolist(),model='explicit_supplied_not_geometry_derived'),
        material=dict(density_kg_m3=1050.,friction=.5,measured=False),shapes=part['shapes'],provenance=dict(test='runtime zero-step annular admission'))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native',type=Path,required=True);p.add_argument('--sha256',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert sha(a.native)==a.sha256 # BEFORE actual extension import
    import legophys,legophys._native as native
    assert Path(native.__file__).resolve()==a.native.resolve() and legophys.__version__=='0.6.1'
    data=json.loads(Path('/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/simple-primitives-260/basic-batch1-designs.json').read_text())
    results=[]
    for pid,part in data.items():
        m=manifest(pid,part);w=legophys.World.from_catalog_part(json.dumps(m),xyz=[0,0,.05])
        actual=w.body_mass_properties()[0];expected=part['inertial']
        errors=dict(mass_kg=abs(actual['mass_kg']-expected['mass_kg']),com_m=float(np.max(np.abs(np.array(actual['center_of_mass_m'])-expected['center_of_mass_m']))),tensor_kg_m2=float(np.max(np.abs(np.array(actual['tensor_kg_m2'])-expected['tensor_kg_m2']))))
        assert errors['mass_kg']<1e-15 and errors['com_m']<1e-15 and errors['tensor_kg_m2']<1e-20
        assert w.tick==0
        results.append(dict(part_id=pid,status='PASS',inertial_readback_roundoff=errors))
    shape=dict(kind='annular_tube',axis='+Z',outer_radius_m=.0024,inner_radius_m=.0016,half_length_m=.0008,pose=dict(xyz=[0,0,0],quat=[1,0,0,0]),end_clip_planes=[])
    part=dict(shapes=[shape],inertial=dict(mass_kg=.00267,center_of_mass_m=[.0001,-.0002,.0003],tensor_kg_m2=[[2e-8,1e-9,0],[1e-9,3e-8,0],[0,0,4e-8]]))
    m=manifest('annular_probe',part)
    probe=copy.deepcopy(m);probe['part_id']='solid_probe';probe['shapes']=[dict(kind='cylinder',radius_m=.0005,half_length_m=.0004,pose=dict(xyz=[0,0,0],quat=[1,0,0,0]))]
    w=legophys.World.from_catalog_part(json.dumps(m),xyz=[0,0,.05]);w.add_catalog_part(json.dumps(probe),[0,0,.05],[1,0,0,0])
    bore=w.current_contacts();assert not bore,'probe wholly in bore must not contact solid outer cylinder'
    w=legophys.World.from_catalog_part(json.dumps(m),xyz=[0,0,.05]);w.add_catalog_part(json.dumps(probe),[.0018,0,.05],[1,0,0,0])
    wall=w.current_contacts();assert any(x[0]==1 and x[1]==2 and x[2]<0 for x in wall),'probe intersecting annular wall must contact'
    bad=copy.deepcopy(m);bad['shapes'][0]['end_clip_planes']=[dict(normal=[0,0,1],offset_m=0)]
    try:legophys.World.from_catalog_part(json.dumps(bad))
    except ValueError as e:assert 'never ignored' in str(e)
    else:raise AssertionError('nonempty clip was silently ignored')
    missing=copy.deepcopy(m);del missing['shapes'][0]['end_clip_planes'];legophys.World.from_catalog_part(json.dumps(missing))
    result=dict(status='PASS_RUNTIME_ZERO_STEP',version=legophys.__version__,native=str(a.native),native_sha256=a.sha256,
        steps=0,basic_parts=results,bore_contacts=bore,wall_contacts=wall,empty_clips='accepted',absent_clips='accepted',nonempty_clips='explicitly rejected, not implemented yet',
        warning='Unclipped import/inertial/bore coverage only. No drop/rest/stack/runtime adoption. Engine NOT fully qualified; original grasp-slip RED preserved.')
    with a.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
