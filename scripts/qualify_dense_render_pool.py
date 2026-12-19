"""Owner-scheduled, renderer-only Metal qualification. No trainer or disk RGB.

Serial and parallel run identical ordered request streams in distinct pools.
Stock A/A controls run AFTER pool shutdown and use full intersection labels.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from so101.control_model.dense_render_pool import DenseRenderPool
from so101.control_model.dense_render_request import Admission,CATALOG,local

BASE = [('E-000-1736-grasp',53),('C-000-1835-view',53),('C-000-1841-view',53),('E-000-1713-grasp',53)]
SWITCH = [('E-heldleaf-1736-place',440),('I00004-s1835-b75-view',53),('I00010-s1841-b101-view',53),('E-held000-1713-place',440)]


def requests(catalog):
    admission = Admission(catalog)
    plan = []
    for rid, frame in BASE+[(rid,f+1) for rid,f in BASE]+SWITCH+BASE:
        for path in admission.train:
            md = json.loads((path/'episode.json').read_text())
            lo,hi = md['range_observations']
            if md['recording_id'] != rid or not lo <= frame < hi-50: continue
            offset = frame-lo
            rows = [json.loads(v) for v in (path/'frames.jsonl').read_text().splitlines()][offset:offset+51]
            req = dict(source=str(path),episode=md,pile_sha256=admission.recs[rid]['pile_sha256'],offset=offset,
                       frames=[r['source_frame'] for r in rows],ticks=[r['tick'] for r in rows],roles=rows[0]['command_roles'],audit_masks=True)
            admission.check(req)
            plan.append(req)
            break
        else: raise ValueError(f'missing fixture {rid}:{frame}')
    assert len({r['pile_sha256'] for r in plan[:4]}) == 4
    return plan


def emit(**record): print(json.dumps(record,allow_nan=False),flush=True)


def arm(plan,catalog,parallel,limit):
    out = []
    with DenseRenderPool(catalog=catalog,limit_bytes=limit) as pool:
        for n in range(0,len(plan),4):
            started = time.monotonic()
            wave = []
            for i in range(4):
                pool.submit(i,n+i,plan[n+i])
                if not parallel: wave.append(pool.result(i,n+i))
            if parallel: wave = [pool.result(i,n+i) for i in range(4)]
            elapsed = time.monotonic()-started
            tele = [r['telemetry'] for r in wave]
            overlap = max(0.,min(t['end'] for t in tele)-max(t['begin'] for t in tele))
            emit(arm='parallel' if parallel else 'serial',first_ordinal=n,wall_seconds=elapsed,
                 four_way_worker_overlap_s=overlap,
                 four_way_label_or_rgb_overlap_s=max(0.,min(t['rgb_end'] for t in tele)-max(t['label_begin'] for t in tele)),
                 four_way_rgb_call_overlap_s=max(0.,min(t['rgb_end'] for t in tele)-max(t['rgb_begin'] for t in tele)),memory=pool.watch.data,
                 rows=[dict(telemetry=t,accounting=v['accounting'],last=v['last']) for t,v in zip(tele,wave)])
            assert len({t['pid'] for t in tele}) == 4 and [t['ordinal'] for t in tele]==list(range(n,n+4))
            assert parallel or overlap==0
            for i,r in enumerate(wave):
                req = plan[n+i]; im, = r['last']['images']; a=r['accounting']
                assert im['seed']==1108+req['frames'][0] and im['tick']==req['ticks'][0] and im['source_frame']==req['frames'][0]
                assert len(r['labels'])==a['label_calls']==51 and a['rgb_frames']==1 and a['fallback_frames']==0
                assert r['telemetry']['binding']==('build' if n==0 else 'resident' if n==4 else 'rebind')
            out.extend(wave)
    return out


def diff(a,b):
    v = np.abs(a.astype(np.int16)-b)
    return dict(max_code=int(v.max()),different_channels=int(np.count_nonzero(v)))


def check(a,b,repeat):
    d=diff(a,b)
    assert repeat['max_code']<=1 and repeat['different_channels']<=23 and d['max_code']<=1 and d['different_channels']<=min(23,max(8,4*repeat['different_channels']+4)), (d,repeat)
    return d


def stock(req):
    from so101.control_model.dense_wrist import DenseWristScene
    from so101.control_model.live_amodal import LiveAmodal
    raw = local(req['episode']['dense_recording'])
    sc = DenseWristScene.open(raw,variant='metal_ad_rgb')
    sc.audit_masks = True
    am = LiveAmodal(raw,sc)
    rows = []
    for f,t in zip(req['frames'],req['ticks']):
        r = sc.wrist_labels(f)
        boxes=am.boxes(sc,f,allow_missing=True,signed=True)
        r.update(source_frame=f,tick=t,amodal_valid=[float(b is not None) for b in boxes],amodal_features=[b if b is not None else (0.,)*5 for b in boxes]);rows.append(r)
    f=req['frames'][0]
    return rows,sc.render_wrist(f),sc.render_wrist(f)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--catalog',default=CATALOG);p.add_argument('--limit-gib',type=float,default=52);args=p.parse_args()
    import platform,subprocess
    from importlib.metadata import version
    from so101.control_model.dense_render_request import CATALOG_SHA
    emit(stage='protocol',git_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
         platform=platform.platform(),mitsuba=version('mitsuba'),drjit=version('drjit'),catalog_sha256=CATALOG_SHA,
         resolution=[320,240],spp=1024,samples_per_pass=256,variant='metal_ad_rgb',limit_gib=args.limit_gib)
    plan=requests(args.catalog);limit=int(args.limit_gib*2**30)
    # Start with the requested simultaneous producers; same fixed plan in both arms.
    par=arm(plan,args.catalog,True,limit);seq=arm(plan,args.catalog,False,limit)
    for n,(s,r) in enumerate(zip(seq,par)):
        assert s['labels']==r['labels']
        delta=diff(s['rgb'],r['rgb']);assert delta['max_code']<=1 and delta['different_channels']<=23,delta
        emit(ordinal=n,matched_labels=51,serial_parallel_delta=delta)
    useful_overlap = [min(v['telemetry']['rgb_end'] for v in par[n:n+4]) -
                      max(v['telemetry']['label_begin'] for v in par[n:n+4]) for n in (0,4,8,12)]
    assert max(useful_overlap)>0, ('no measured four-way label/RGB overlap',useful_overlap)
    # Every switch and source return: compare with a separately opened stock scene.
    for n in range(8,16):
        req=plan[n];rows,a,b=stock(req);repeat=diff(a,b)
        assert rows==par[n]['labels'],n
        blocked=[r['projected_disk_pixels']-r['visible_mask_pixels'][1] for r in rows if 'projected_disk_pixels' in r]
        if n==8: assert sum(0 < v < r['projected_disk_pixels'] for v,r in zip(blocked,rows))==48
        emit(ordinal=n,stock_fields_exact=True,stock_repeat=repeat,stock_parallel=check(a,par[n]['rgb'],repeat),stock_serial=check(a,seq[n]['rgb'],repeat),blocked_disk_pixels=blocked)
    emit(status='passed',measure='fresh-current RGB plus 51 live labels; renderer wall, not optimizer')


if __name__=='__main__': main()
