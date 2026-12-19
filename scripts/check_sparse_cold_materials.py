"""CPU binding and actual label parity on sparse32 recordings, no RGB or Metal timing."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import mitsuba as mi
import numpy as np
import so101.live_dense_photo as core
import so101.dense_planar_print as printing
from so101.control_model.dense_render_request import local
from so101.control_model.dense_wrist import DenseWristScene
from so101.control_model.live_amodal import LiveAmodal


class Shared(DenseWristScene):
    scene_local_materials=True


def run(raw,cls,frame):
    h=hashlib.sha256();solids=[];ptrs=set();printed=[]
    def array(a):
        x=np.asarray(getattr(a,'matrix',a));assert x.dtype.kind in 'bifu',(type(a),x.dtype);h.update(str((x.shape,x.dtype.str)).encode());h.update(x.tobytes())
    def material(m):
        b=m.bsdf();ptrs.add(b.ptr);params=mi.traverse(b)
        for k in sorted(params.keys()):h.update(k.encode());array(params[k])
    mesh0,print0=core._mesh,printing.printed_group
    def mesh(*args,**kw):
        m=mesh0(*args,**kw);solids.append(m.face_count());array(m.faces_buffer());array(m.vertex_positions_buffer());array(m.attribute_buffer('vertex_color'));material(m);return m
    def print_group(lib,name,*args):
        group=print0(lib,name,*args);m=group['print'];printed.append(name);array(m.faces_buffer());array(m.vertex_positions_buffer());array(m.vertex_texcoords_buffer());material(m);return group
    with patch.object(core,'_mesh',mesh),patch.object(printing,'printed_group',print_group):
        s=cls.open(raw,variant='llvm_ad_rgb')
    s.first_hit_labels=s.audit_masks=True;am=LiveAmodal(raw,s)
    labels=[(s.wrist_labels(f),am.boxes(s,f,allow_missing=True,signed=True)) for f in (frame,frame+1,frame+50)]
    return dict(meshes=len(solids),solid_triangles=sum(solids),texture_parts=printed,manifest=h.hexdigest(),labels=labels),len(ptrs)


def resolve_file(folder,name):
    p=folder/name;return p if p.exists() else local(p.readlink())


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('receipt',type=Path);a=parser.parse_args();seen=set();candidate=None
    for s in json.loads(a.receipt.read_text())['steps']:
        if not 161<=s['step']<=169:continue
        for row in s['batch_live_samples']:
            if row['row'] in seen:continue
            seen.add(row['row']);md=json.loads((local(row['source'])/'episode.json').read_text());src=local(md['dense_recording']);f=resolve_file(src,'episode.npz')
            with np.load(f,allow_pickle=False) as pack:parts={json.loads(t)['part_id'] for t in json.loads(pack['texts'].item())}
            if parts&printing.SUPPORTED and (candidate is None or len(parts&printing.SUPPORTED)>candidate[0]):candidate=(len(parts&printing.SUPPORTED),row['row'],src,row['images'][0]['source_frame'])
    assert candidate,'no supported textured print in real sparse trace'
    _,rid,src,frame=candidate
    with tempfile.TemporaryDirectory() as tmp:
        raw=Path(tmp)
        for name in ('episode.npz','frozen_command_source.json'):(raw/name).symlink_to(resolve_file(src,name))
        x,n=run(raw,DenseWristScene,frame);gc.collect();y,m=run(raw,Shared,frame)
        assert x==y and m<n and x['texture_parts'];print(json.dumps(dict(recording=rid,frames=[frame,frame+1,frame+50],mesh_manifest=x['manifest'],solid_meshes=x['meshes'],solid_triangles=x['solid_triangles'],texture_parts=x['texture_parts'],actual_mesh_bsdfs=[n,m],cpu_fields_exact=True)))


if __name__=='__main__':main()
