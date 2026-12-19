"""Offline audit; no renderer invocation. No saving claim without a correct, matched resident return."""
import argparse
import hashlib
import json
from pathlib import Path


def need(ok,msg):
    if not ok:raise ValueError(msg)


def audit(rows,rc):
    need(rows and rows[0]['variant']=='metal_ad_rgb' and (rows[0]['spp'],rows[0]['pass_spp'],rows[0]['frame_wh'])==(1024,256,[320,240]),'invalid header')
    counts={a:sum(r.get('stage')=='frame' and r['arm']==a for r in rows) for a in ('shared','isolated')}
    if rc!=0 or not rows[-1].get('complete'):return {'complete':False,'rc':rc,'frames':counts,'verdict':'No performance verdict: failed or incomplete'}
    expected=['v_first','v_move','v_seed','v_pre','p_first','p_move','p_seed','p_fixed','p_displaced','p_restore','v_return','v_next','p_return']
    groups={a:[r for r in rows if r.get('arm')==a and r.get('stage')=='frame'] for a in counts}
    for a,frames in groups.items():need([r['name'] for r in frames]==expected,'missing/misordered frames '+a)
    for x,y in zip(groups['shared'],groups['isolated']):need(all(x[k]==y[k] for k in ('name','scene','frame','seed','pose','mask_sha')),'mismatched render state/occlusion mask')
    need(all(r['request_to_image_s']>=r['worker_wall_s']>=0 and 0<=r['before']<=r['after'] for frames in groups.values() for r in frames),'invalid time boundary or graph counter')
    order=rows[0]['order'].split('-');need(set(order)==set(groups),'bad arm names')
    rep={a:{r['name']:r['delta'] for r in rows if r.get('arm')==a and r.get('stage')=='repeat'} for a in counts}
    need(all(set(v)=={'v_return','p_move','p_return'} for v in rep.values()),'missing repeats')
    need(all(d['max_code']<=1 and d['different_channels']<=23 for arm in rep.values() for d in arm.values()),'unstable repeats')
    numeric=[r for r in rows if r.get('stage')=='numeric'];need([r['name'] for r in numeric]==expected,'missing quality checks')
    for r in numeric:
        d=r['comparison'];q=rep[order[0]].get(r['name']);limit=min(23,max(8,4*q['different_channels']+4)) if q else 8
        need(r['passed'] and r['mask_pose_exact'] and d['max_code']<=1 and d['different_channels']<=limit,'RGB outside repeat envelope')
    tests=[r for r in rows if r.get('stage')=='contrast'];need({r['kind'] for r in tests}=={'wrist','seed','jaw','as_change','as_restore','return'},'missing stale controls')
    for r in tests:need(r['passed'] and r['roi_pixels']>=16 and r['stock_contrast']['max_code']>=2 and r['stock_contrast']['different_channels']>=.01*3*r['roi_pixels'] and r['stale']['mae']>=100*max(r['correct']['mae'],1e-6),'invalid stale control')
    results={}
    for a in counts:
        frames={r['name']:r for r in groups[a]};pre=frames['v_pre'];ret=frames['v_return']
        need(pre['before']==pre['after']>0 and ret['before']==pre['after'],'VIEW not prewarmed as claimed')
        memory=[r for r in rows if r.get('stage')=='aggregate_memory' and r['arm']==a];need(len(memory)==1,'missing memory samples')
        m=memory[0];need(m['successful_samples']>0 and m['sampled_peaks']['both_resident']['physical_footprint_bytes']>0,'unmeasured combined footprint')
        opens=[r for r in rows if r.get('stage')=='open' and r['arm']==a];need([r['scene'] for r in opens]==['V','P'],'bad build order')
        # Do not sum from one stage into another: _mesh includes some load_dict
        # calls, total worker build includes all constructor calls and sync.
        results[a]=dict(opens=opens,workers=[r for r in rows if r.get('stage')=='worker_ready' and r['arm']==a],
                        times={k:{x:v[x] for x in ('request_to_image_s','worker_wall_s','worker_cpu_s','before','after','registry_before')} for k,v in frames.items()},
                        peak_footprint_bytes=m['sampled_peaks']['all']['physical_footprint_bytes'],peak_rss_bytes=m['sampled_peaks']['all']['rss_bytes'],
                        both_resident_peak=m['sampled_peaks']['both_resident'],sampling_max_gap_s=m['max_interval_s'])
    A,B=[results[a]['times']['v_return'] for a in ('shared','isolated')]
    return dict(complete=True,source=rows[0]['source'],quality_passed=True,results=results,
                resident_return_shared_minus_isolated_s=A['request_to_image_s']-B['request_to_image_s'],
                observed_registry_isolation_prevented_rerecord=A['after']>A['before'] and B['after']==B['before'],
                max_rgb_code=max(r['comparison']['max_code'] for r in numeric),max_rgb_different_channels=max(r['comparison']['different_channels'] for r in numeric))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('jsonl',type=Path);p.add_argument('receipt',type=Path);a=p.parse_args()
    raw=a.jsonl.read_bytes();rows=[json.loads(l) for l in raw.splitlines() if l.lstrip().startswith(b'{')]
    print(json.dumps(dict(receipt_sha256=hashlib.sha256(raw).hexdigest(),**audit(rows,json.loads(a.receipt.read_text())['returncode'])),indent=2,allow_nan=False))
