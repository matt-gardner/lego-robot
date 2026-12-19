"""CPU feasibility of SIMULATED full planner geometry, kept separate from observed planner commands. No actor inputs or admissions written."""
import argparse,collections,json,zipfile,math
from pathlib import Path
import cv2,numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from so101.live_dense_photo import _Library,PROFILES
from so101.control_model.dense_tape import read,write,sha,starts
from so101.control_model.command import CommandEntity


def project(points,origin,basis,focal):
    xyz=np.einsum('ij,jk->ik',points-origin,basis,optimize=False);depth=-xyz[:,2]
    if np.min(depth)<=.001 or not np.isfinite(xyz).all():return None,'near_plane_or_behind_camera'
    uv=xyz[:,:2]/depth[:,None]*[focal,-focal]+[160.,120.];(cx,cy),(w,h),a=cv2.minAreaRect(uv.astype('float32'));theta=np.deg2rad(a)
    if w<h:w,h=h,w;theta+=np.pi/2
    box=[cx/320,cy/240,w/400,h/400,float((theta+np.pi/2)%np.pi-np.pi/2)]
    try:CommandEntity('bound','object',tuple(box))
    except ValueError:return None,'outside_command_schema'
    return box,None


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('collection',type=Path);p.add_argument('ldraw',type=Path);p.add_argument('out',type=Path);p.add_argument('--held',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);cat=read(a.collection/'collection.json'); train=cat['validation_segments' if a.held else 'train_segments'];records={};errors=[]
    with np.load(PROFILES/'dense_arm_visual_v1.npz',allow_pickle=False) as pack:rig=json.loads(pack['meta'].item());cam=rig['camera'];focal=120/np.tan(np.deg2rad(rig['wrist_fovy'])/2)
    with zipfile.ZipFile(a.ldraw/'complete.zip') as archive:
        lib=_Library(archive,a.ldraw)
        for seg in map(Path,train):
            md=read(seg/'episode.json');rid=md['recording_id'];raw=Path(md['dense_recording']);rh=md['recording_sha256'];assert sha(raw/'episode.npz')==rh and sha(seg/'frames.jsonl')==md['frames_sha256'];rows=[json.loads(line) for line in (seg/'frames.jsonl').read_text().splitlines()];ix=starts(rows,4,50);assert len(ix)==md['eligible_starts'];frozen=read(raw/'frozen_command_source.json');r=records.setdefault(rid,dict(command=md['task'],seed=md['scene_seed'],recording_sha256=rh,eligible=0,current_all_roles=0,current_and_all_50=0,issues={}));r['eligible']+=len(ix)
            try:
                with np.load(raw/'episode.npz',allow_pickle=False) as z:
                    idx=int(z['target']);text=json.loads(json.loads(z['texts'].item())[idx]);obj=z['bodies'][:,idx];link=z['links'][:,cam['link']];assert frozen['target_part']==text['part_id'] and frozen['target_index']==idx
                vertices,_=lib.part(text['part_id'],text['frame']);unique=np.unique(vertices.reshape(-1,3),axis=0);hull=unique[ConvexHull(unique).vertices];disk=None
                if md['task'] in ('push','place'):
                    xy=frozen['goal_xy'];xy=list(map(float,xy.split(','))) if isinstance(xy,str) else xy;ang=np.arange(1024)*2*np.pi/1024;rad=.008 if md['task']=='push' else .010;disk=np.column_stack([xy[0]+rad*np.cos(ang),xy[1]+rad*np.sin(ang),np.full(1024,-.003)])
                valid=[];examples={};issues=collections.Counter();frame_boxes=[]
                for row in rows:
                    f=row['source_frame'];R=Rotation.from_quat(np.roll(link[f,3:],-1)).as_matrix();origin=link[f,:3]+R@cam['pos'];basis=R@cam['rot'];target=hull@Rotation.from_quat(np.roll(obj[f,3:],-1)).as_matrix().T+obj[f,:3];boxes=[]
                    for pts in ([target] if disk is None else [target,disk]):
                        b,reason=project(pts,origin,basis,focal);boxes.append(b)
                        if reason:issues[reason]+=1
                    valid.append(all(b is not None for b in boxes));frame_boxes.append(boxes)
                    if (rid=='C-000-1802-grasp' and f==110) or (rid.startswith('I00032-') and f==90):examples[str(f)]=boxes
                r['current_all_roles']+=sum(valid[i] for i in ix);r['current_and_all_50']+=sum(all(valid[i:i+51]) for i in ix);r['issues']=dict(collections.Counter(r['issues'])+issues);r.setdefault('diagnostic_examples',{}).update(examples)
                write(a.out/(seg.parent.name+'.simulated-box-targets.json'),dict(provenance='simulated reference geometry; NOT an observation-derived planner stream',recording_sha256=rh,source_frames=[r0['source_frame'] for r0 in rows],roles=rows[0]['command_roles'],boxes=frame_boxes,visibility='separate nearest-hit computation required; not inferred from box geometry'))
            except (ValueError,KeyError,StopIteration) as e:errors.append(dict(recording=rid,error=str(e)))
    counts={k:sum(r[k] for r in records.values()) for k in ('eligible','current_all_roles','current_and_all_50')};write(a.out/'summary.json',dict(schema='simulated-amodal-feasibility-v1',status='offline simulated planner geometry/forecast label feasibility, not production admission or planner-predicted coverage',collection_sha256=sha(a.collection/'collection.json'),records=records,errors=errors,counts=counts));print(len(records),counts,errors)
if __name__=='__main__':main()
