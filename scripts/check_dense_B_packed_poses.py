"""Geometry-only regression for the opt-in packed B scene. No RGB rendering or training."""
import argparse
import gc
import json
import os
import time
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np
from so101.live_dense_photo import RecordedPhotoRenderer


def main():
    p=argparse.ArgumentParser();p.add_argument('episode',type=Path);p.add_argument('receipt',type=Path);a=p.parse_args();ref={};rows=[]
    for packed in (False,True):
        os.environ['SO101_PACK_GEOMETRY']=str(int(packed));r=RecordedPhotoRenderer.open(a.episode)
        yy,xx=np.mgrid[:240,:320];uv=mi.Point2f((xx.ravel()+.5)/320,(yy.ravel()+.5)/240);byname={s.id():s for s in r._sc.shapes()};target=r.grounding['target_index']
        for i in [0,r.num_observations//4,r.num_observations//2,r.num_observations-1]:
            t=time.monotonic();r._frame(i);dr.sync_thread();setup=time.monotonic()-t
            rays,_=r._sc.sensors()[0].sample_ray(0,.5,uv,mi.Point2f(.5));si=r._sc.ray_intersect(rays);depth=np.asarray(si.t).copy();hit=mi.Bool(False)
            if packed:
                for name in r._target_meshes:hit |= si.shape==byname[name]
            else:hit=si.instance==byname[f'b{target}']
            mask=np.asarray(hit).copy();row={'packed':packed,'index':i,'geometry_update_s':setup,'target_pixels':int(mask.sum())};rows.append(row)
            if not packed:ref[i]=depth,mask;continue
            old,old_mask=ref[i];valid=np.isfinite(depth)&np.isfinite(old);err=np.abs(depth[valid]-old[valid]);row.update(target_pixel_disagreement=int(np.count_nonzero(mask!=old_mask)),hit_disagreement=int(np.count_nonzero(np.isfinite(depth)!=np.isfinite(old))),depth_p999_m=float(np.quantile(err,.999)),depth_max_m=float(err.max()))
        del r;gc.collect()
    tmp=a.receipt.with_suffix('.tmp');tmp.write_text(json.dumps(rows,indent=2));tmp.replace(a.receipt);print(json.dumps(rows))
    assert all(v.get('target_pixel_disagreement',0)<=1 and v.get('hit_disagreement',0)<=1 and v.get('depth_p999_m',0)<1e-5 for v in rows)


if __name__=='__main__':main()
