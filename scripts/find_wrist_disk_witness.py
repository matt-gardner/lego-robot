"""Fixture selection: find partially occluded *visible* destinations. Not a performance benchmark."""
import argparse
import json
from pathlib import Path
import so101.control_model.dense_wrist as w

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('episode', type=Path)
p.add_argument('--frames',type=int,nargs=3,metavar=('START','STOP','STEP'),required=True)
a=p.parse_args()
w.DenseWristScene.first_hit_labels=True
s=w.DenseWristScene.open(a.episode,variant='llvm_ad_rgb')
disk,box=w.projected_disk_mask,w.oriented_box_from_mask
pixels={}
def capture_disk(*args):
    m=disk(*args); pixels['projected']=int(m.sum()); return m
def capture_box(m):
    pixels['visible']=int(m.sum()); return box(m)
w.projected_disk_mask=capture_disk; w.oriented_box_from_mask=capture_box
for i in range(*a.frames):
    r=s.wrist_labels(i)
    assert r['command_roles'][-1]=='destination'
    if 0 < pixels['visible'] < pixels['projected']:
        print(json.dumps(dict(frame=i,**pixels,blocked=pixels['projected']-pixels['visible'])),flush=True)
