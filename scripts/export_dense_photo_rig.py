"""One-time appearance import. Live renderer consumes only exported mesh/rig data."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

LINKS = ('shoulder','upper_arm','lower_arm','wrist','gripper','moving_jaw_so101_v1')
ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT/'rust/legophys/fasttests/fixtures/stack_place_3003_press.json'


def export(to):
    m=mj.MjModel.from_xml_string(json.loads(FIXTURE.read_text())['compiled']['xml'])
    d=mj.MjData(m); mj.mj_kinematics(m,d); mj.mj_camlight(m,d)
    ids=[m.body(n).id for n in LINKS]
    def attachment(bid, pos, mat):
        while bid and bid not in ids:
            assert not m.body_jntnum[bid]; bid=int(m.body_parentid[bid])
        base=d.xmat[bid].reshape(3,3); local_p=base.T@(pos-d.xpos[bid]); local_rot=base.T@mat.reshape(3,3)
        return {'link':ids.index(bid) if bid else -1,'pos':local_p.tolist(),'rot':local_rot.tolist()}
    c=m.camera('wrist_cam').id
    meta={'fixture_sha256':hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),'links':LINKS,'camera':attachment(m.cam_bodyid[c],d.cam_xpos[c],d.cam_xmat[c]),'wrist_fovy':float(m.cam_fovy[c]),'source_fovy':float(m.vis.global_.fovy),'table':int(m.geom('table').id),'geoms':[]}; arrays={}
    for i in range(m.ngeom):
        if m.body(m.geom_bodyid[i]).name in ('goal_left','goal_right','obstacle_box') or m.geom_group[i] not in (0,1,2) or m.geom_rgba[i,3]==0:continue
        g=attachment(m.geom_bodyid[i],d.geom_xpos[i],d.geom_xmat[i]); mid=m.geom_matid[i]; g.update(id=i,size=m.geom_size[i].tolist(),color=(m.mat_rgba[mid,:3] if mid>=0 else m.geom_rgba[i,:3]).tolist())
        kind=mj.mjtGeom(m.geom_type[i]).name.removeprefix('mjGEOM_').lower(); g['kind']=kind
        if kind=='mesh':
            k=m.geom_dataid[i]; arrays[f'v{i}']=m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k]+m.mesh_vertnum[k]]; arrays[f'f{i}']=m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k]+m.mesh_facenum[k]]
        assert kind in ('mesh','plane','box','cylinder'); meta['geoms'].append(g)
    arrays['meta']=np.array(json.dumps(meta)); np.savez_compressed(to,**arrays)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('output',type=Path); export(p.parse_args().output)
