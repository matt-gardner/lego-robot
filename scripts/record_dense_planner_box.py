"""Record an explicitly observed full-instance wrist rectangle at a single decision tick. No automatic guesses at other ticks."""
import argparse,hashlib,math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from so101.control_model.dense_tape import read,write,sha
from so101.control_model.command import CommandEntity


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('packet',type=Path);p.add_argument('observation',type=Path);p.add_argument('out',type=Path);p.add_argument('--corners',nargs=8,type=float,required=True);p.add_argument('--role',required=True);p.add_argument('--evidence',required=True);a=p.parse_args();d=a.packet;o=read(a.observation);f=o['current_frame'];cmd=read(d/'public_command.json');assert o['command_sha256']==sha(d/'public_command.json') and not o['accessed_sim_poses'] and not o['accessed_future_frames']
    assert o['wrist']['file']=='inputs.npz' and o['wrist']['array']=='rgb_wrist'
    with np.load(d/'inputs.npz',allow_pickle=False) as data:rgb=data['rgb_wrist'][f];tick=int(np.rint(data['obs_time_s'][f]/.002))
    h,w,_=rgb.shape;assert hashlib.sha256(rgb.tobytes()).hexdigest()==o['wrist']['sha256'];corners=np.array(a.corners,np.float32).reshape(4,2);assert (corners>=0).all() and (corners<np.array([w,h])).all();(x,y),(u,v),deg=cv2.minAreaRect(corners);theta=math.radians(deg)
    if u<v:u,v=v,u;theta+=math.pi/2
    diag=math.hypot(w,h);box=[x/w,y/h,u/diag,v/diag,(theta+math.pi/2)%math.pi-math.pi/2];entity=CommandEntity('selected-object',a.role,tuple(box));a.out.mkdir(parents=True,exist_ok=False)
    overlay=Image.fromarray(rgb);draw=ImageDraw.Draw(overlay);draw.line([tuple(map(float,xy)) for xy in [*corners,corners[0]]],fill=(0,160,20),width=1);overlay.resize((2*w,2*h)).save(a.out/'overlay.png')
    write(a.out/'annotation.json',dict(schema='observed-wrist-planner-keyframe-v1',status='candidate_requires_live_film_registration',recording_id=d.name,source_frame=f,tick=tick,role=entity.role,entity_id=entity.entity_id,box_known=True,visible=True,full_box_cxcywhr=box,model_box_features=list(entity.box_features),camera_size=[w,h],annotated_corners_xy=corners.tolist(),decision_evidence=a.evidence,command_sha256=o['command_sha256'],wrist_rgb_sha256=o['wrist']['sha256'],source_evidence_sha256=sha(a.observation),method='visual annotation of full object from source selection and current wrist RGB; not a segmentation box or pose projection',other_ticks='unknown; do not copy across unobserved motion'))
if __name__=='__main__':main()
