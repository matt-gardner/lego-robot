"""CPU-only real-recording label/geometry control. Not a production backend or timing test.

Exactly one LLVM scene in a process at a time; each fresh reference has its
own registry. The native harness separately compares to full intersections.
"""
import multiprocessing as mp
from pathlib import Path
import tempfile

import numpy as np

from qualify_dense_render_pool import requests,emit
from so101.control_model.dense_render_request import CATALOG,Admission,local
from so101.control_model.dense_render_owner import Owner
from so101.control_model.dense_wrist import DenseWristScene
from so101.control_model.live_amodal import LiveAmodal


class CpuControl(Owner):
    def _open(self,raw):
        return DenseWristScene.open(raw,variant='llvm_ad_rgb')


def raw_path(md,temp):
    src=local(md['dense_recording']); folder=temp/md['recording_id'];folder.mkdir(exist_ok=True)
    for name in ('episode.npz','frozen_command_source.json'):
        f=src/name;target=f if f.exists() else local(f.readlink())
        if not (folder/name).exists(): (folder/name).symlink_to(target)
    return folder


def observe(sc,am,frames):
    sc.audit_masks=True;result=[]
    for frame in frames:
        labels=sc.wrist_labels(frame);boxes=am.boxes(sc,frame,allow_missing=True,signed=True)
        transforms={}
        for k in sc._pars.keys():
            if k.endswith('.to_world'):
                transforms[k]=np.asarray(sc._pars[k].matrix).copy()
            elif k.startswith('rim') and k.endswith(('vertex_positions','vertex_normals')):
                transforms[k]=np.asarray(sc._pars[k]).copy()
        result.append((labels,boxes,transforms))
    return result


def control(args):
    tmp,requests_,fresh=args;owner=None if fresh else CpuControl(CATALOG);out=[]
    for i,req in enumerate(requests_):
        md=req['episode'];raw=raw_path(md,Path(tmp));md={**md,'dense_recording':str(raw)}
        if fresh:
            assert len(requests_)==1
            sc=DenseWristScene.open(raw,variant='llvm_ad_rgb');sc.first_hit_labels=True;am=LiveAmodal(raw,sc)
        else:
            op=owner.bind(md,req['pile_sha256']);assert op==('build' if i==0 else 'rebind')
            sc=owner.p.scene;am=owner.p.amodal
        frames=[req['frames'][0],req['frames'][4],req['frames'][-1]]
        # End *every* request at current frame, as production does for RGB.
        observed=observe(sc,am,frames);sc._frame(frames[0])
        out.append((observed,sc.target_index,sc.target_part,sc.phrase,None if sc.goal is None else sc.goal.tolist()))
    return out


def main():
    plan=requests(CATALOG);admission=Admission(CATALOG)
    for key,bad in [('frames',[0]*51),('ticks',[]),('offset',-1),('source',str(next(iter(admission.train)).parent)),('pile_sha256','0'*64),('roles',[])]:
        try: admission.check({**plan[0],key:bad})
        except ValueError: pass
        else: raise AssertionError(key)
    with tempfile.TemporaryDirectory() as tmp, mp.get_context('spawn').Pool(1,maxtasksperchild=1) as pool:
        for slot in (0,1,2,3):
            base,switch=plan[slot],plan[8+slot]
            got=pool.apply(control,((tmp,[base,switch,base],False),))
            a,=pool.apply(control,((tmp,[base],True),));b,=pool.apply(control,((tmp,[switch],True),))
            for i,(cand,ref,req) in enumerate(zip(got,[a,b,a],[base,switch,base])):
                assert cand[1:]==ref[1:]
                for (aa,ab,trans),(xx,xy,refs) in zip(cand[0],ref[0]):
                    assert aa==xx and ab==xy,(req['episode']['recording_id'],aa,xx,ab,xy)
                    assert trans.keys()==refs.keys()
                    for k in trans: np.testing.assert_array_equal(trans[k],refs[k],err_msg=k)
                emit(recording=req['episode']['recording_id'],operation='build' if i==0 else 'rebind',frames=[req['frames'][j] for j in (0,4,50)],target=cand[1],part=cand[2],goal=cand[4],mask_pixels=[v[0]['visible_mask_pixels'] for v in cand[0]],disk_pixels=[v[0].get('projected_disk_pixels') for v in cand[0]],fields_exact=True,transform_count=len(cand[0][0][2]))
    emit(status='passed',scope='LLVM first-hit label and pose checks only; no RGB, graph or Metal performance claim')


if __name__=='__main__':main()
