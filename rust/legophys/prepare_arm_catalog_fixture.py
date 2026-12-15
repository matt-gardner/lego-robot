#!/usr/bin/env python3
"""Capture ordinary compiled fixtures through the existing decoder, ZERO steps.
No native World snapshots; no MuJoCo dynamics; old real loader still validates
all canonical inertials/geometry/FK on the legacy one-body scene.
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,v):
    with p.open('x') as f:json.dump(v,f,allow_nan=False);f.write('\n')
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    native_path=Path('/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1/catalog-clipped-runtime-002/unpacked/legophys/_native.cpython-312-aarch64-linux-gnu.so')
    assert sha(native_path)=='8f21bb71e31e91fc29d2a6af1ee26140236f87e4fb40b867d6b8b1d304d6ade4'
    import legophys,legophys._native as native,legophys.mjcf_scene as decoder,mujoco as mj
    assert Path(native.__file__).resolve()==native_path.resolve() and legophys.__version__=='0.6.2'
    source=Path('/mnt/dockyard/lego-robot-data/outputs/arm-catalog-pile-adapter-001/arm.xml')
    assets=Path('/mnt/dockyard/lego-robot-data/lego-canonical/piles/assets/robot-model/assets')
    actual=legophys.World;captured={}
    class Capture:
        @staticmethod
        def from_compiled(xml,description):
            captured['xml']=xml;captured['description']=json.loads(description)
            return actual.from_compiled(xml,description)
    def forbidden(*args,**kwargs):raise AssertionError('MuJoCo dynamics forbidden')
    mj.mj_step=forbidden
    decoder.World=Capture
    world,names,radii,dt=decoder.load(source,assets)
    assert world.tick==0 and len(captured['description']['objects'])==1
    a.out.mkdir(parents=True,exist_ok=False)
    root=ET.fromstring(captured['xml']);wb=root.find('worldbody')
    free=[b for b in list(wb) if b.tag=='body' and (b.find('freejoint') is not None or b.find("joint[@type='free']") is not None)]
    assert len(free)==1 and free[0].get('name')=='adapter_placeholder'
    wb.remove(free[0]);assert not root.findall('.//freejoint') and not root.findall(".//joint[@type='free']")
    with (a.out/'arm-no-free.xml').open('x') as f:f.write(ET.tostring(root,encoding='unicode')+'\n')
    with (a.out/'arm-with-placeholder.xml').open('x') as f:f.write(captured['xml']+'\n')
    save(a.out/'compiled-with-mjcf-body.json',captured['description'])
    empty=dict(captured['description']);empty['objects']=[];empty['body_names']=[];empty['qpos_offsets']=[]
    save(a.out/'compiled-robot-only.json',empty)
    meshes={}
    for node in root.findall('./asset/mesh'):
        file=Path(node.get('file'));path=file if file.is_absolute() else assets/file
        meshes[str(path)]=sha(path)
    files={p.name:sha(p) for p in a.out.iterdir() if p.is_file()}
    save(a.out/'pins.json',dict(schema='arm-catalog-ordinary-fixture-v1',source_xml=str(source),source_xml_sha256=sha(source),
        decoder_native_sha256=sha(native_path),versions=dict(legophys=legophys.__version__,mujoco=mj.__version__),
        dt_s=float(dt),q0=empty['q'],meshes=meshes,files=files,native_steps=0,mujoco_steps=0,
        warning='Compiled numeric/geometry protocol, NOT native World snapshot. Empty BEFORE front-door test exemption changes no actual construction/dynamics arithmetic.'))
    print(json.dumps(dict(path=str(a.out),dt_s=dt,q0=empty['q'],native_steps=0,mujoco_steps=0,files=files),indent=2))
if __name__=='__main__':main()
