"""Simulated planner commands: project the full selected geometry at the requested recorded wrist pose. No image, pose or depth cache."""
import json,math,os,zipfile
from pathlib import Path
import cv2,numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from so101.live_dense_photo import _Library,DEFAULT_LDRAW
from so101.control_model.command import CommandEntity


def project(points,origin,basis,focal,role):
    xyz=np.einsum('ij,jk->ik',points-origin,basis,optimize=False);depth=-xyz[:,2]
    if not np.isfinite(xyz).all() or np.min(depth)<=.001:raise ValueError('Unrepresentable live amodal target')
    uv=xyz[:,:2]/depth[:,None]*[focal,-focal]+[160.,120.];(cx,cy),(w,h),a=cv2.minAreaRect(uv.astype('float32'));theta=np.deg2rad(a)
    if w<h:w,h=h,w;theta+=np.pi/2
    return CommandEntity(role,role,(cx/320,cy/240,w/400,h/400,float((theta+np.pi/2)%np.pi-np.pi/2))).box_features


class LiveAmodal:
    def __init__(self,raw,scene):
        root=Path(os.environ.get('SO101_LDRAW_SOURCE',DEFAULT_LDRAW));idx=scene.target_index
        with np.load(raw/'episode.npz',allow_pickle=False) as z: text=json.loads(json.loads(z['texts'].item())[idx])
        assert text['part_id']==scene.target_part
        with zipfile.ZipFile(root/'complete.zip') as ar: tri,_=_Library(ar,root).part(text['part_id'],text['frame'])
        vertices=np.unique(tri.reshape(-1,3),axis=0);self.hull=vertices[ConvexHull(vertices).vertices];self.disk=None
        if scene.goal is not None:
            ang=np.arange(1024)*2*np.pi/1024;rad=.008 if scene.phrase=='push' else .010;self.disk=scene.goal+rad*np.stack([np.cos(ang),np.sin(ang),np.zeros_like(ang)],axis=1)

    def boxes(self,scene,i):
        body=scene._bodies[i,scene.target_index];cam=scene._rig['camera'];link=scene._links[i,cam['link']];rot=Rotation.from_quat(np.roll(link[3:],-1)).as_matrix();origin=link[:3]+rot@cam['pos'];basis=rot@cam['rot'];focal=120/np.tan(np.deg2rad(scene._rig['wrist_fovy'])/2)
        world=self.hull@Rotation.from_quat(np.roll(body[3:],-1)).as_matrix().T+body[:3];boxes=[project(world,origin,basis,focal,'object')]
        if self.disk is not None:boxes.append(project(self.disk,origin,basis,focal,'destination'))
        return boxes
