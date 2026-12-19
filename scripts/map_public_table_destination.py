"""Calibrated wall→wrist plane transfer. FK only, no dynamics, part poses, true goal coordinates or actor depth."""
import argparse, io, json, math, zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import mujoco as mj
import numpy as np
from PIL import Image,ImageDraw
from so101.control_model.dense_tape import read,write,sha


def plane_map(pos,right,up,forward,focal,wh,z):
    # Homography [table x, table y, 1] -> homogeneous continuous UV.
    R=np.stack([right,-up,forward]);return np.array([[focal,0,wh[0]/2],[0,focal,wh[1]/2],[0,0,1.]])@np.column_stack([R[:,0],R[:,1],R@(np.array([0,0,z])-pos)])


def uv(H,p):
    q=np.column_stack([p,np.ones(len(p))])@H.T
    if np.any(np.abs(q[:,2])<1e-10):raise ValueError('horizon crossing')
    return q[:,:2]/q[:,2:],q[:,2]


def load_rgb(p,i):
    with zipfile.ZipFile(p) as arc:b=arc.read(f'{i:06d}.png')
    return np.array(Image.open(io.BytesIO(b)).convert('RGB'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('packet',type=Path);p.add_argument('robot_xml',type=Path);p.add_argument('fixture',type=Path);p.add_argument('frame',type=int);p.add_argument('out',type=Path);a=p.parse_args();d=a.packet;cam=read(d/'camera.json');cmd=read(d/'public_command.json');label=read(d/'label_receipt.json');assert cmd['source_camera']=='external' and cmd['source_timestamp']==0 and cmd['phrase']=='push' and cam['model_fixture_sha256']==sha(a.fixture);wh=[cam['width'],cam['height']];ext=label['external_camera'];table=ET.fromstring(read(a.fixture)['compiled']['xml']).find(".//geom[@name='table']");assert table.get('type')=='plane';z=float(table.get('pos').split()[2]);assert z==-.003
    fw=np.asarray(ext['forward']);up=np.asarray(ext['up']);right=np.cross(fw,up);external=plane_map(np.asarray(ext['pos']),right,up,fw,wh[1]*ext['frustum_near']/(ext['frustum_top']-ext['frustum_bottom']),wh,z)
    model=mj.MjModel.from_xml_path(str(a.robot_xml));data=mj.MjData(model);names=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
    with np.load(d/'aligned_controls.npz') as obs:
        q=obs['obs_joint_positions_rad'][a.frame];tick=int(obs['obs_completed_ticks'][a.frame])
    for name,val in zip(names,q,strict=True):data.qpos[model.jnt_qposadr[model.joint(name).id]]=val
    mj.mj_kinematics(model,data);mj.mj_camlight(model,data);i=model.camera('wrist_cam').id;rot=data.cam_xmat[i].reshape(3,3);wrist=plane_map(data.cam_xpos[i],rot[:,0],rot[:,1],-rot[:,2],wh[1]/(2*np.tan(np.deg2rad(model.cam_fovy[i]/2))),wh,z);H=wrist@np.linalg.inv(external)
    entity=next(e for e in cmd['entities'] if e['role']=='destination');src=np.array(entity['box_cxcywhr'][:2])*wh;center,_=uv(np.linalg.inv(external),np.array([src]));ang=np.linspace(0,2*np.pi,256,endpoint=False);circle=center+.008*np.stack([np.cos(ang),np.sin(ang)],axis=1);pixel,depth=uv(wrist,circle);assert np.all(depth>0);(cx,cy),(u,v),deg=cv2.minAreaRect(pixel.astype('float32'));theta=np.deg2rad(deg);u,v=(u,v) if u>=v else (v,u);theta+=math.pi/2 if cv2.minAreaRect(pixel.astype('float32'))[1][0]<cv2.minAreaRect(pixel.astype('float32'))[1][1] else 0;diag=math.hypot(*wh);box=[cx/wh[0],cy/wh[1],u/diag,v/diag,(theta+math.pi/2)%math.pi-math.pi/2]
    left=load_rgb(d/'external.png.zip',a.frame);rightim=load_rgb(d/'wrist.png.zip',a.frame);a.out.mkdir(parents=True,exist_ok=False)
    Image.fromarray(np.concatenate([left,rightim],axis=1)).resize((wh[0]*4,wh[1]*2)).save(a.out/'synchronized-cameras.png')
    # Independent candidate image correspondences. Pile/jaw keypoints are NOT table landmarks.
    sift=cv2.SIFT_create(contrastThreshold=.015);k1,s1=sift.detectAndCompute(cv2.cvtColor(left,cv2.COLOR_RGB2GRAY),None);k2,s2=sift.detectAndCompute(cv2.cvtColor(rightim,cv2.COLOR_RGB2GRAY),None);near=[]
    if s1 is not None and s2 is not None and len(s2)>=2:
        for best,runner in cv2.BFMatcher().knnMatch(s1,s2,k=2):
            if best.distance>=.72*runner.distance:continue
            v1=np.array(k1[best.queryIdx].pt)+.5;v2=np.array(k2[best.trainIdx].pt)+.5;pred,_=uv(H,v1[None,:]);err=float(np.linalg.norm(pred[0]-v2));
            if err<=2:near.append(dict(wall=v1.tolist(),wrist=v2.tolist(),residual_px=err))
    im=Image.fromarray(rightim);draw=ImageDraw.Draw(im);draw.line([tuple(x) for x in [*pixel,pixel[0]]],fill=(255,0,255),width=1); im.resize((wh[0]*2,wh[1]*2)).save(a.out/'goal-overlay.png')
    write(a.out/'mapping.json',dict(schema='public-table-homography-proposal-v1',command_id=cmd['command_id'],frame=a.frame,tick=tick,command_sha256=sha(d/'public_command.json'),camera_sha256=sha(d/'camera.json'),fixture_sha256=sha(a.fixture),robot_xml_sha256=sha(a.robot_xml),measured_joints_rad=q.tolist(),plane_z_m=z,radius_m=.008,wall_center_px=src.tolist(),wall_to_wrist=H.tolist(),proposed_full_box_cxcywhr=box,positive_depth=True,nearby_image_matches=near,plane_registration_validated=False,visibility=None,actor_geometry_known=False,scope='Not admission. Must identify independent noncollinear table-plane landmarks in both observed images and validate source/rig convention; nearby texture matches alone are insufficient.'))
    print(cmd['command_id'],a.frame,tick,box,'unverified nearby image matches',len(near))
if __name__=='__main__':main()
