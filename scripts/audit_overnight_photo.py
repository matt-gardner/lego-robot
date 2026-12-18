"""Independent camera and receipt checks for one dense replay; does not step physics."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

FIXTURE = Path(__file__).resolve().parents[1] / 'rust/legophys/fasttests/fixtures/stack_place_3003_press.json'
LINKS = ('shoulder','upper_arm','lower_arm','wrist','gripper','moving_jaw_so101_v1')
JOINTS = ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def audit(episode, plan, partial):
    out = plan / 'photo'
    read = lambda path: json.loads(path.read_text())
    with np.load(episode/'episode.npz') as data:
        pos, recorded, t = data['q'], data['links'], data['t']
    ids = np.load(plan/'frames.npy')
    setup, ground, inputs = [read(out/name) for name in ('setup.json','grounding.json','inputs.json')]
    assert setup['recording_sha256'] == inputs['recording_sha256'] == digest(episode/'episode.npz')
    assert inputs['indices_sha256'] == digest(plan/'frames.npy')
    assert ground['source_sha256'] == digest(out/'source.png')
    assert setup['fixture_sha256'] == digest(FIXTURE)
    model = mj.MjModel.from_xml_string(read(FIXTURE)['compiled']['xml'])
    d = mj.MjData(model); cam = model.camera('wrist_cam').id
    joint = [model.joint(s).qposadr[0] for s in JOINTS]; link = [model.body(s).id for s in LINKS]
    parent = model.cam_bodyid[cam]; offset = model.cam_pos[cam]; attitude = Rotation.from_quat(np.roll(model.cam_quat[cam],-1))
    while parent not in link:
        assert parent and not model.body_jntnum[parent]
        rot = Rotation.from_quat(np.roll(model.body_quat[parent],-1))
        offset = model.body_pos[parent] + rot.apply(offset); attitude = rot * attitude
        parent = model.body_parentid[parent]
    cam_parent = link.index(parent); max_pos = max_rot = max_cam = max_camrot = 0.
    for i in ids:
        d.qpos[joint] = pos[i]; mj.mj_kinematics(model,d); mj.mj_camlight(model,d)
        truth = Rotation.from_quat(np.roll(recorded[i,:,3:],-1,axis=-1))
        derived = Rotation.from_matrix(d.xmat[link].reshape(-1,3,3))
        max_pos = max(max_pos,float(np.max(np.linalg.norm(d.xpos[link]-recorded[i,:,:3],axis=1))))
        max_rot = max(max_rot,float(np.max((truth.inv()*derived).magnitude())))
        cam_from_link = recorded[i,cam_parent,:3] + truth[cam_parent].apply(offset)
        cam_rot = truth[cam_parent] * attitude
        max_cam = max(max_cam,float(np.linalg.norm(d.cam_xpos[cam]-cam_from_link)))
        max_camrot = max(max_camrot,float((cam_rot.inv()*Rotation.from_matrix(d.cam_xmat[cam].reshape(3,3))).magnitude()))
    assert max(max_cam, max_camrot, max_pos, max_rot) < 1e-7
    expected = {f'wrist_{i:04d}.png' for i in ids}; hashes = read(out/'wrist_sha256.json')
    if not partial:
        done = read(out/'complete.json')
        assert len(expected) == done['frames'] and set(hashes) == expected and done['wrist_hashes_sha256'] == digest(out/'wrist_sha256.json')
    for name,h in hashes.items():
        im=cv2.imread(str(out/name),cv2.IMREAD_UNCHANGED)
        assert name in expected and digest(out/name)==h and im.shape==(240,320,3) and im.dtype==np.uint8
    with np.load(episode/'inputs.npz') as data:
        assert np.array_equal(data['obs_time_s'],t)
    result={'planned':len(ids),'verified_wrist_frames':len(hashes),'complete':not partial,
            'observations_time_aligned_with_inputs':True,'wrist_camera_vertical_fov_deg':float(model.cam_fovy[cam]),
            'max_body_position_error_m':max_pos,'max_body_orientation_error_rad':max_rot,
            'max_wrist_camera_center_error_m':max_cam,'max_wrist_camera_orientation_error_rad':max_camrot,
            'source_sha256':ground['source_sha256'],'original_verification_sha256':digest(episode/'episode.verify.json'),
            'renderer_setup_sha256':digest(out/'setup.json')}
    print(json.dumps(result,indent=2))
    if not partial:
        target=out/'independent_audit.json'; tmp=target.with_suffix('.tmp'); tmp.write_text(json.dumps(result,indent=2)); tmp.replace(target)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('episode',type=Path); p.add_argument('plan',type=Path); p.add_argument('--partial',action='store_true'); a=p.parse_args(); audit(a.episode,a.plan,a.partial)
