"""Trainer-owner-only Metal ABBA gate for one exact sparse request. No optimizer or fallback."""
import argparse
import json
import os
import time
from pathlib import Path

from qualify_dense_render_pool import check,diff
from so101.control_model.dense_render_request import local
from so101.control_model.dense_render_pool import DenseRenderPool


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);p.add_argument('--step',type=int,default=161);p.add_argument('--member',type=int,default=1);args=p.parse_args()
    s=next(s for s in json.loads(args.receipt.read_text())['steps'] if s['step']==args.step);w=s['pile_windows'][args.member];r=s['batch_live_samples'][args.member]
    src=local(r['source']);md=json.loads((src/'episode.json').read_text());off=r['sample_index'];rows=[json.loads(line) for line in (src/'frames.jsonl').read_text().splitlines()][off:off+51];assert len(rows)==51 and w['recording']==md['recording_id'] and rows[0]['source_frame']==w['source_frame_start']
    req=dict(source=str(src),episode=md,pile_sha256=w['pile_id'],offset=off,frames=[z['source_frame'] for z in rows],ticks=[z['tick'] for z in rows],roles=rows[0]['command_roles'],audit_masks=True)
    ims=[];gold=None
    for setting in ('0','1','1','0'):
        os.environ['SO101_DENSE_SCENE_LOCAL_MATERIALS']=setting
        with DenseRenderPool(1) as pool:
            start=time.monotonic();pool.submit(0,0,req);v=pool.result(0,0);wall=time.monotonic()-start
        a,t=v['accounting'],v['telemetry'];im,=v['last']['images'];assert t['scene_local_materials']==(setting=='1') and a['scene_loads']==a['rgb_frames']==a['graph_recordings']==1 and a['label_calls']==51 and a['fallback_frames']==0 and im['seed']==1108+w['source_frame_start']
        if gold is None: gold=v['labels']
        assert v['labels']==gold
        ims.append(v['rgb']);print(json.dumps(dict(materials=setting,recording=w['recording'],start_frame=w['source_frame_start'],wall_s=wall,accounting=a,memory=t['memory'])),flush=True)
    repeat=diff(ims[0],ims[-1]);print(json.dumps(dict(status='passed',stock_repeat=repeat,shared_vs_stock=[check(ims[0],im,repeat) for im in ims[1:3]],labels_exact=True)))


if __name__=='__main__':main()
