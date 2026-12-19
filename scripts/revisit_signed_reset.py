"""Frozen s1875 signed-command check on saved real Rust reset, no stepping or policy calls."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from so101.control_model.dense_tape import read,sha,write
from so101.control_model.live_amodal import LiveAmodal
from so101.live_dense_photo import PROFILES


def main():
    p=argparse.ArgumentParser();p.add_argument('episode',type=Path);p.add_argument('reset',type=Path);a=p.parse_args();md=read(a.episode/'episode.json');raw=Path(md['dense_recording']);receipt=read(a.reset/'reset.json');first=json.loads((a.episode/'frames.jsonl').open().readline());assert first['tick']==0 and not first['prior_valid'] and first['previous_applied'] is None
    assert sha(raw/'episode.npz')==md['recording_sha256']==receipt['recording_sha256']=='93f9854580e6a510bb5e7721dd3c4bd4bb25ed9942d6fe033edbae15b1ef19e3'
    with np.load(raw/'episode.npz') as rec,np.load(a.reset/'reset-state.npz') as r,np.load(PROFILES/'dense_arm_visual_v1.npz') as profile:
        for k in ('links','bodies','q'):np.testing.assert_array_equal(r[k],rec[k][0])
        assert rec['t'][0]==0 and np.all(rec['t'][1:]>0)
        s=SimpleNamespace(target_index=receipt['target_index'],target_part=receipt['target_part'],_links=r['links'][None],_bodies=r['bodies'][None],_rig=json.loads(profile['meta'].item()),goal=None,phrase='grasp')
    g=LiveAmodal(raw,s);assert g.boxes(s,0,allow_missing=True)==[None];box,=g.boxes(s,0,signed=True)
    result=dict(case=md['recording_id'],tick=0,reset_receipt_sha256=sha(a.reset/'reset.json'),reset_state_sha256=sha(a.reset/'reset-state.npz'),box_features=list(box),signed_geometry_known=True,visibility_remeasured=False,causal_state_steps_available=1,actual_preceding_applied_commands=0,status='unexecuted_missing_causal_history',actual_policy_prefix=[],physical_outcome=None);dest=a.reset/'signed-initial-command.json';write(dest,result);print(result)
if __name__=='__main__':main()
