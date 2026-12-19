"""CPU-only real-recording label/geometry control. Not a production backend or timing test."""
import gc
import json
from pathlib import Path
import tempfile

import drjit as dr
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
        transforms={k:np.asarray(sc._pars[k]).copy() for k in sc._pars.keys() if k.endswith('.to_world') or k.startswith('rim') and k.endswith(('vertex_positions','vertex_normals'))}
        result.append((labels,boxes,transforms))
    return result


def main():
    plan=requests(CATALOG)
    admission=Admission(CATALOG)
    for key,bad in [('frames',[0]*51),('ticks',[]),('offset',-1),('source',str(next(iter(admission.train)).parent)),('pile_sha256','0'*64),('roles',[])]:
        try: admission.check({**plan[0],key:bad})
        except ValueError: pass
        else: raise AssertionError(key)
    with tempfile.TemporaryDirectory() as tmp:
        for slot in (0,1,2,3):
            owner=CpuControl(CATALOG)
            for i in (slot,8+slot,12+slot):
                req=plan[i];md=req['episode'];raw=raw_path(md,Path(tmp));md={**md,'dense_recording':str(raw)}
                op=owner.bind(md,req['pile_sha256']);assert op==('build' if i<4 else 'rebind')
                sc=owner.p.scene
                frames=[req['frames'][0],req['frames'][4],req['frames'][-1]]
                # Leave the old scene at the next recording's first requested frame when possible.
                if i<4 and slot in (1,2): frames=[frames[0]]
                got=observe(sc,owner.p.amodal,frames)
                fresh=DenseWristScene.open(raw,variant='llvm_ad_rgb');ref=observe(fresh,LiveAmodal(raw,fresh),frames)
                assert (sc.target_index,sc.target_part,sc.phrase)==(fresh.target_index,fresh.target_part,fresh.phrase)
                np.testing.assert_equal(sc.goal,fresh.goal)
                for (a,b,trans),(x,y,refs) in zip(got,ref):
                    assert a==x and b==y,(md['recording_id'],a,x,b,y)
                    assert trans.keys()==refs.keys()
                    for k in trans: np.testing.assert_array_equal(trans[k],refs[k],err_msg=k)
                emit(recording=md['recording_id'],operation=op,frames=frames,target=sc.target_index,part=sc.target_part,goal=None if sc.goal is None else sc.goal.tolist(),mask_pixels=[v[0]['visible_mask_pixels'] for v in got],disk_pixels=[v[0].get('projected_disk_pixels') for v in got],fields_exact=True,transform_count=len(got[0][2]))
                del fresh,sc;gc.collect();dr.flush_malloc_cache()
            owner.close()
    emit(status='passed',scope='LLVM label and pose checks only; no RGB, graph or Metal performance claim')


if __name__=='__main__':main()
