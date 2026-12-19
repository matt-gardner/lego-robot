"""Compare opt-in window reuse against recomputing every frame in an independent scene.

--cpu-label-only is an explicit LLVM test oracle (no RGB claim); default uses
production spawn/Metal and must be scheduled by the native trainer owner.
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np

from qualify_dense_render_pool import requests,check,diff
from so101.control_model.dense_render_request import CATALOG,local


def shifted(r, n):
    start=r['offset']+n
    w=[json.loads(line) for line in (local(r['source'])/'frames.jsonl').read_text().splitlines()][start:start+51]
    return {**r,'offset':start,'frames':[x['source_frame'] for x in w],'ticks':[x['tick'] for x in w]}


def arm(plan,cpu,reuse):
    if cpu:
        from check_dense_render_rebind_cpu import CpuControl
        owner=CpuControl(CATALOG);owner.p.graph_reuse=False
        # No traced CPU RGB used as evidence. Run the same frame restoration as RGB.
        def at_current(sc,f):
            sc._frame(f);return np.zeros((240,320,3),np.uint8)
        open_scene=owner._open
        def test_open(raw):
            sc=open_scene(raw);sc.render_wrist=lambda f:at_current(sc,f);return sc
        owner._open=test_open
    else:
        from so101.control_model.dense_render_pool import DenseRenderPool
        owner=DenseRenderPool(nslots=1)
    results=[]
    try:
        for ordinal,r in enumerate(plan):
            q=dict(r,reuse_label_window=reuse)
            if cpu: v=owner(q)
            else: owner.submit(0,ordinal,q);v=owner.result(0,ordinal)
            acc=v['accounting']; im,=v['last']['images'];assert im['source_frame']==r['frames'][0] and im['seed']==1108+r['frames'][0] and acc['rgb_frames']==1 and acc['fallback_frames']==0
            assert acc['label_window_hits']+acc['label_calls']==51 and acc['label_calls']==acc['label_window_misses']
            results.append(v)
    finally: owner.close()
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cpu-label-only',action='store_true');args=p.parse_args()
    plan0=requests(CATALOG);a,b=plan0[0],plan0[8];b1=shifted(b,1)
    # Compare adjacent, same-frame repeat and command/goal rebind cases. Destination
    # disk is partially blocked at f444 and f490; frame 441 is fresh RGB after a hit.
    plan=[a,shifted(a,1),b,b1,b1,{**b1,'audit_masks':False},a]
    ref=arm(plan,args.cpu_label_only,False);gc.collect();got=arm(plan,args.cpu_label_only,True)
    repeat=diff(ref[3]['rgb'],ref[4]['rgb'])
    for i,(r,v,h) in enumerate(zip(ref,got,[0,50,0,50,51,0,0],strict=True)):
        assert r['labels']==v['labels'] and v['accounting']['label_window_hits']==h
        for k in ('current_geometry_known','current_visibility','future_invalid_geometry','projection_contract'):
            assert r['last'][k]==v['last'][k]
        if not args.cpu_label_only:
            delta=diff(r['rgb'],v['rgb']);assert delta['max_code']<=1 and delta['different_channels']<=23
            if i in (3,4): check(r['rgb'],v['rgb'],repeat)
        print(json.dumps(dict(ordinal=i,hits=h,misses=51-h,label_rows_exact=51,miss_label_s=v['last']['label_seconds'],
              uncached_label_s=r['last']['label_seconds'],variant='CPU-label-only' if args.cpu_label_only else 'metal_ad_rgb',
              rgb_delta=None if args.cpu_label_only else delta)),flush=True)
    print(json.dumps(dict(status='passed',label_rows=len(plan)*51,native_rgb_checked=not args.cpu_label_only)))


if __name__=='__main__':main()
