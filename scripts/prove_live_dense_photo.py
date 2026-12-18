"""Bounded array-only proof; no training, PNG inputs, or PNG outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from so101.live_dense_photo import RecordedPhotoRenderer


def main():
    p=argparse.ArgumentParser();p.add_argument('episode',type=Path);p.add_argument('receipt',type=Path);p.add_argument('--indices',type=int,nargs=2,required=True);a=p.parse_args(); t=time.monotonic();r=RecordedPhotoRenderer.open(a.episode);result={'scene_open_s':time.monotonic()-t,'command':r.command,'grounding':r.grounding,'renders':[]}; print('scene open',result['scene_open_s'],flush=True)
    ims=[]
    for tag,i in [('source',None),('wrist',a.indices[0]),('wrist',a.indices[1])]:
        t=time.monotonic();im=r.render_source() if i is None else r.render_wrist(i);elapsed=time.monotonic()-t
        assert im.dtype==np.uint8 and im.shape==((300,400,3) if i is None else (240,320,3)) and np.ptp(im)>20
        item={'kind':tag,'source_observation_index':i,'shape':im.shape,'dtype':'uint8','seconds':elapsed,'rgb_sha256':hashlib.sha256(im.tobytes()).hexdigest()}; print(item,flush=True);result['renders'].append(item);ims.append(im)
    assert np.array_equal(ims[0],r.render_source()) and not np.array_equal(ims[1],ims[2]); assert 'mujoco' not in sys.modules
    result.update(source_frozen_after_wrist=True,mujoco_imported=False,spp=1024,output_encoding='uncompressed contiguous row-major RGB'); tmp=a.receipt.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(a.receipt)


if __name__=='__main__':main()
