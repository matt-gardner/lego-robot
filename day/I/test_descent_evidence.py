import hashlib, json, tempfile, unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from descent_evidence import first_sustained, inspect


class EvidenceTests(unittest.TestCase):
    def test_sustained(self):
        self.assertEqual(first_sustained([1,3,1,3,4],2),3)
        self.assertIsNone(first_sustained([2,4,2],2))
        self.assertEqual(first_sustained([3,3],2),0)

    def test_rotating_carrier_not_slip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); save=lambda n,v:(p/n).write_text(json.dumps(v)); goal=[.01,0]; t=np.arange(4)*.034
            rw=Rotation.from_euler('z',np.array([[0],[30],[60],[90]]),degrees=True); q=np.roll(rw.as_quat(),1,axis=1)
            links=np.zeros((4,6,7));links[:,4,3:]=q
            b=np.zeros((4,1,7));b[:,0,:3]=rw.apply([.01,0,0]);b[:,0,3:]=q
            np.savez(p/'episode.npz',t=t,phase=['place']*4,bodies=b,links=links,touch=json.dumps([[[4,1],[5,1]]]*4))
            digest=hashlib.sha256((p/'episode.npz').read_bytes()).hexdigest();save('ordinary_place_command.json',dict(xy_goal_m=goal));cmd=hashlib.sha256((p/'ordinary_place_command.json').read_bytes()).hexdigest()
            save('manifest.json',dict(attempt_id='fixture',target=0,result=dict(dt=.002,seating_feedback=[{'t':.104}]),recording_sha256=digest,ordinary_place_command_sha256=cmd))
            save('check.json',dict(bit_exact=True,replay_energy_checked=True));save('ordinary_replay_endpoint.json',dict(recording_sha256=digest,command_sha256=cmd));save('landing_boundaries.json',{'rows':[dict(entering='place',t_s=0.)]})
            report=inspect(p); end=report['last_obs_before_seat'];self.assertLess(end['jaw_frame_translation_mm'],1e-10);self.assertLess(np.linalg.norm(end['brick_minus_rigid_xyz_mm']),1e-10);self.assertGreater(end['goal_error_mm'],10);self.assertEqual(report['jaw_bin_counts'],{'(4, 5)':4})
