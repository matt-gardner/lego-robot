"""CPU correctness only: verify the stale-acceleration control changes enough target pixels.

Uses stock labels, never renders or times RGB. This does not test native graph replay.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import so101.control_model.dense_wrist as w


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('place_recording',type=Path);a=p.parse_args()
    s=w.DenseWristScene.open(a.place_recording,variant='llvm_ad_rgb')
    frame=490; target=s.target_index
    old=s._bodies[frame,target].copy(); other=s._bodies[358,target].copy()
    poses=s._links[frame].copy(); other_bodies=np.delete(s._bodies[frame],target,axis=0).copy()
    box=w.oriented_box_from_mask
    seen=[]
    def capture(m):
        seen.append(m.copy());return box(m)
    w.oriented_box_from_mask=capture
    masks=[]
    for t in (old,other,old):
        s._bodies[frame,target]=t;s._index=None;seen.clear()
        labels=s.wrist_labels(frame)
        assert labels['command_roles']==['object','destination']
        assert np.array_equal(poses,s._links[frame]) and np.array_equal(other_bodies,np.delete(s._bodies[frame],target,axis=0))
        masks.append(seen[0])
    assert np.array_equal(masks[0],masks[2]);roi=np.logical_xor(masks[0],masks[1])
    assert int(roi.sum())>=16
    print(json.dumps(dict(target_pixels=[int(m.sum()) for m in masks],target_mask_sha=[hashlib.sha256(m.tobytes()).hexdigest() for m in masks],xor_pixels=int(roi.sum()),target_translation_m=float(np.linalg.norm(old[:3]-other[:3])))))


if __name__=='__main__':main()
