"""CPU label-ray witness only; no RGB or performance timings. Both poses are actual adjacent recorded states."""
import argparse
import json
from pathlib import Path
import drjit as dr
import mitsuba as mi
import numpy as np
from scipy.spatial.transform import Rotation as R
from so101.control_model.dense_wrist import DenseWristScene


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode',type=Path);p.add_argument('--start',type=int,default=504);p.add_argument('--end',type=int,default=535);a=p.parse_args()
    s=DenseWristScene.open(a.episode,variant='llvm_ad_rgb');jaws=[g for g in s._rig['geoms'] if g['link']==5];assert len(jaws)==1
    j=next(z for z in s._sc.shapes() if z.id()==f'r{jaws[0]["id"]}')
    def masks(f):
        s._frame(f);ray,_=s._sc.sensors()[0].sample_ray(0,.5,s.pixel_centers,mi.Point2f(.5));hit=s._sc.ray_intersect_preliminary(ray);return [np.asarray(hit.instance==z).copy() for z in (j,s.target_shape)]
    prev=masks(a.start)
    for i in range(a.start+1,a.end+1):
        curr=masks(i);roi=prev[0]&curr[1]
        print(json.dumps(dict(pair=[i-1,i],target_mask_xor=int(np.logical_xor(prev[1],curr[1]).sum()))),flush=True)
        if roi.any():
            # Re-evaluate the newer geometry/camera/target with ONLY the old jaw
            # transform relative to the wrist. This controls for camera and brick motion.
            pose=s._links[i,5].copy();w0,w1=s._links[i-1,4],s._links[i,4];j0=s._links[i-1,5]
            rot=lambda t:R.from_quat(np.roll(t[3:],-1));x=rot(w1)*rot(w0).inv()
            s._links[i,5]=np.r_[w1[:3]+x.apply(j0[:3]-w0[:3]),np.roll((x*rot(j0)).as_quat(),1)]
            s._index=None; held=masks(i);s._links[i,5]=pose;s._index=None
            isolated=roi&held[0]
            print(json.dumps(dict(pair=[i-1,i],jaw_id=j.id(),prev_jaw_now_target=int(roi.sum()),confirmed_jaw_revealed_target=int(isolated.sum()),target_now=int(curr[1].sum()))),flush=True)
        prev=curr


if __name__=='__main__':main()
