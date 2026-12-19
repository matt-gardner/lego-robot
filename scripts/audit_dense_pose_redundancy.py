"""Read-only count of exact pose reuse opportunities in actual consumed label windows.
No rendered pixels/labels or trainer state are cached. Excludes the jump to each window.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from so101.control_model.dense_render_request import local
from so101.control_model.dense_tape import sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);p.add_argument('--first',type=int,default=8);p.add_argument('--last',type=int,default=10);a=p.parse_args()
    steps={s['step']:s for s in json.loads(a.receipt.read_text())['steps']};groups=defaultdict(list)
    for i in range(a.first,a.last+1):
        step=steps[i];assert len(step['batch_live_samples'])==step['batch_size']==8
        for row in step['batch_live_samples']:
            assert row['label_calls']==51 and row['cached_label_frames']==0
            md=json.loads((local(row['source'])/'episode.json').read_text()); f=row['images'][0]['source_frame'];assert row['first_target_frame']==f+1 and row['last_target_frame']==f+50
            fpath=local(md['dense_recording'])/'episode.npz';fpath=fpath if fpath.exists() else local(fpath.readlink())
            groups[(fpath,row['recording_sha256'],row['row'])].append(f)
    total=Counter()
    for (path,digest,rid),frames in groups.items():
        assert sha(path)==digest
        c=Counter(windows=len(frames))
        with np.load(path,allow_pickle=False) as pack:
            for k in ('bodies','links'):
                poses=pack[k]
                for f in frames:
                    w=np.ascontiguousarray(poses[f:f+51]);assert len(w)==51 and w.shape[-1]==7
                    bits=w.view(np.uint8).reshape(51,w.shape[1],-1);same=(bits[1:]==bits[:-1]).all(axis=-1)
                    c[k+'_rows']+=int(same.size);c[k+'_identical']+=int(same.sum());c[k+'_all_same_frames']+=int(same.all(axis=-1).sum())
        total.update(c);print(json.dumps(dict(recording=rid,**c)))
    print(json.dumps(dict(total=total)))


if __name__=='__main__':main()
