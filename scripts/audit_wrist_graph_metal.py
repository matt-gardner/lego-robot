"""Offline replay receipt checks. No native imports; partial/unsupported runs have no speed result."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def require(c,msg):
    if not c:raise ValueError(msg)


def within_stock_repeat(row):
    a,b=row['stock_repeat'],row['candidate']
    return (0<=a['max_code']<=1 and 0<=b['max_code']<=1 and
            0<=a['different_channels']<=23 and
            0<=b['different_channels']<=min(23,max(8,4*a['different_channels']+4)))


def adjacent_status(before,after):
    if before is None or after is None or before < 0 or after < before:
        raise ValueError('invalid recording counts')
    if after==0:return 'no recording; replay not established'
    if before==0:return 'first recording'
    if before!=after:return 're-recording'
    return 'reuse (recording count unchanged)'


def audit(rows):
    require(rows and rows[0].get('variant')=='metal_ad_rgb' and rows[0].get('spp')==1024 and rows[0].get('pass_spp')==256,'wrong profile')
    if not rows[-1].get('complete'):
        return dict(complete=False,last_stage=rows[-1].get('stage'),last_name=rows[-1].get('name'),
                    last_completed_probe=next((dict(arm=r['arm'],name=r['name']) for r in reversed(rows) if r.get('stage')=='state_probe'),None),
                    unusable_or_stale_controls=[r.get('mode') for r in rows if r.get('stage')=='unusable_contrast' or r.get('stage')=='counterfactual' and not r['passed']],
                    quality_outliers=[r['name'] for r in rows if r.get('stage')=='quality' and (not within_stock_repeat(r) or not r['mask_labels_pose_exact'])],
                    state_probes_finished=sum(r.get('stage')=='state_probe' for r in rows),latency_verdict='not established; inspect stderr and rc')
    names=['view_initial','view_move','view_seed','target_before','target_after','jaw_before','jaw_after','place_initial','place_objmove','place_restore','view_return','view_next']
    states={arm:[r for r in rows if r.get('arm')==arm and r.get('stage')=='state_probe'] for arm in ('B','A0','A1')}
    require(all([r['name'] for r in arm]==names for arm in states.values()),'incomplete state schedule')
    for triplet in zip(*states.values()):
        for k in ('scene','frame','seed','pose_sha','labels','mask_hashes'):
            require(triplet[0][k]==triplet[1][k]==triplet[2][k],f'probe {triplet[0]["name"]}: mismatch in {k}')
    checks=[r for r in rows if r.get('stage')=='counterfactual']
    require({r['mode'] for r in checks}=={'pose','seed','switch','target_motion','jaw_uncover','as','as_restore','switch_back'},'missing counterfactual')
    require(all(r['passed'] and r['roi_pixels']>=16 and r['stock_contrast']['max_code']>=2 and
                r['stock_contrast']['different_channels']>=.01*3*r['roi_pixels'] and
                r['candidate_to_stale']['mae']>=100*max(r['candidate_to_correct']['mae'],1e-6) for r in checks),'weak counterfactual')
    records={s:[r['recordings_after'] for r in states['B'] if r['scene']==s] for s in ('V','P')}
    require(all(v and max(v)>0 and v==sorted(v) for v in records.values()),'no evidence of per-scene recording')
    quality=[r for r in rows if r.get('stage')=='quality']
    require([r['name'] for r in quality]==names,'missing quality assessment')
    worst=lambda tag:max(r[tag]['max_code'] for r in quality)
    exact=lambda: all(r[k]['different_channels']==0 for k in ('candidate','stock_repeat') for r in quality)
    require(all(r['mask_labels_pose_exact'] and within_stock_repeat(r) for r in quality),'state or stock-repeat quality guard failed')
    require(rows[-1]['state_gate'] is True,'state gate not passed')
    res=dict(complete=True,state_gate=True,exact_state_probe_images=exact(),byte_exact_observed=rows[-1]['byte_exact_observed'],
             recording_counts=records,stock_repeat_max_code=worst('stock_repeat'),candidate_max_code=worst('candidate'),
             counterfactuals=[{k:r[k] for k in ('mode','roi_pixels','candidate_to_stale','candidate_to_correct')} for r in checks])
    lat={arm:[r for r in rows if r.get('stage')=='latency' and r['arm']==arm] for arm in states}
    if not any(lat.values()):return res
    require(all(len(r)==5 for r in lat.values()),'incomplete timing arms')
    for triplet in zip(*lat.values()):
        for k in ('ordinal','frame','pose_sha','seed','advance'):
            require(triplet[0][k]==triplet[1][k]==triplet[2][k],'timed streams differ')
    for seq in lat.values():
        require(all(y['frame']==x['frame']+x['advance'] for x,y in zip(seq,seq[1:])),'timed stream not causal')
    valid=[i for i,r in enumerate(lat['B']) if i>0 and r['recordings_after']==r['recordings_before'] and r['recordings_after']>0]
    require(len(valid)>=2 and valid[-2:]==[3,4], 'no stable warm replay')
    qc=[r for r in rows if r.get('stage')=='latency_quality']
    require(len(qc)==5 and all(within_stock_repeat(r) for r in qc),'timed quality outside stock-repeat envelope')
    require(rows[-1]['timing_state_guard'] is True,'timing state guard not passed')
    per_case={}
    for name in ('view_move','target_after','jaw_after','view_return','view_next'):
        data=[r for r in rows if r.get('stage')=='checked_adjacent_latency' and r['name']==name]
        if data:
            require(len(data)==3 and {r['arm'] for r in data}==set(states),'unmatched adjacent arms')
            require(all(r['pose_sha']==data[0]['pose_sha'] for r in data),'different adjacent poses')
            c=next(r for r in data if r['arm']=='B');stock=[r['wall_s'] for r in data if r['arm']!='B']
            per_case[name]=dict(stock_range_s=[min(stock),max(stock)],candidate_s=c['wall_s'],status=adjacent_status(c['recordings_before'],c['recordings_after']))
    res['checked_cases']=per_case
    require(rows[-1]['byte_exact_observed']==(exact() and all(r[k]['different_channels']==0 for r in qc for k in ('candidate','stock_repeat'))),'wrong exact flag')
    res['timed_arms']={arm:dict(build_s=next(r['wall_s'] for r in rows if r.get('stage')=='build' and r['arm']==arm),
                                first_s=seq[0]['wall_s'],matched_warm_s=[seq[i]['wall_s'] for i in valid],
                                matched_warm_median_s=median(seq[i]['wall_s'] for i in valid),
                                matched_warm_cpu_s=median(seq[i]['main_cpu_s'] for i in valid),
                                counts=[r['recordings_after'] for r in seq]) for arm,seq in lat.items()}
    res['warm_poses']=[lat['B'][i]['frame'] for i in valid]
    return res


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('jsonl',type=Path);args=p.parse_args()
    raw=args.jsonl.read_bytes();rows=[json.loads(s) for s in raw.splitlines() if s.lstrip().startswith(b'{')]
    print(json.dumps(dict(receipt_sha256=hashlib.sha256(raw).hexdigest(),**audit(rows)),indent=2,allow_nan=False))
