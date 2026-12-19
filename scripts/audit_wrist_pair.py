"""Offline audit for the short Metal graph pair receipt. Does not launch/render."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def require(c,s):
    if not c:raise ValueError(s)


def within(rep,c):
    return (0<=rep['max_code']<=1 and 0<=rep['different_channels']<=23 and
            0<=c['max_code']<=1 and 0<=c['different_channels']<=min(23,max(8,4*rep['different_channels']+4)))


def audit(rows,rc):
    h=rows[0];require((h['variant'],h['spp'],h['pass_spp'],h['frame_wh'])==('metal_ad_rgb',1024,256,[320,240]),'profile mismatch')
    case=h['case'];f={'wrist':63,'target':155,'jaw':508}[case];schedule=[(f,f+1108),(f+1,f+1108),(f+1,f+1109),(f+2,f+1110),(f+3,f+1111)]
    arms={arm:[r for r in rows if r.get('stage')=='frame' and r.get('arm')==arm] for arm in ('B','A0','A1')}
    for arm,seq in arms.items():
        require(len(seq)<=5 and [(r['frame'],r['seed']) for r in seq]==schedule[:len(seq)],f'{arm} pose/seed order')
        for i,r in enumerate(seq):require(r['ordinal']==i,f'{arm} ordinal')
    for seq in arms.values():
        for b,s in zip(arms['B'],seq):
            require(all(b[k]==s[k] for k in ('pose_sha','target_sha','jaw_sha')), 'mismatched target mask, jaw, or geometry')
    matches=[r for r in rows if r.get('stage')=='matched'];rejects=[r for r in rows if r.get('stage') in ('rejected','invalid_roi')]
    base=dict(case=case,source=h['source'],returncode=rc,frames={a:len(seq) for a,seq in arms.items()},
              comparisons=[{k:r[k] for k in ('against','stock_arm','ordinal','candidate','stock_repeat','fields','mask_pose_exact') if k in r} for r in rows if r.get('stage') in ('partial_comparison','rejected')],
              rejection=rejects,quality_vs_repeat=[(r['ordinal'],r['candidate'],r['stock_repeat']) for r in matches])
    if rc!=0 or rows[-1].get('stage')!='complete':return dict(**base,verdict='no qualified latency; partial or failed run')
    require(rows[-1]['state_valid'] and rows[-1]['warm_reuse'] and all(len(seq)==5 for seq in arms.values()),'incomplete/gate failure')
    require(len(matches)==5 and all(r['ordinal']==i and r['passed'] and within(r['stock_repeat'],r['candidate']) for i,r in enumerate(matches)),'RGB outside stock variation')
    checks=[r for r in rows if r.get('stage')=='counterfactual'];require([r['kind'] for r in checks]==['pose','seed'],'missing negative controls')
    require(all(r['passed'] and r['roi_pixels']>=16 and r['stock_contrast']['max_code']>=2 and r['stock_contrast']['different_channels']>=.01*3*r['roi_pixels'] and r['wrong']['mae']>=100*max(1e-6,r['correct']['mae']) for r in checks),'weak counterfactual')
    # Exclude warm same-pose seed-only requests. The last two observations
    # move and use production frame-derived seeds, not a held-pose replay.
    for r in arms['B'][-2:]:require(r['recording_before']==r['recording_after'] and r['recording_after']>0,'unproven warm replay')
    warm={a:[seq[i]['wall_s'] for i in (3,4)] for a,seq in arms.items()}
    builds={r['arm']:r['wall_s'] for r in rows if r.get('stage')=='build'}
    require(set(builds)==set(arms),'missing build')
    return dict(**base,verdict='qualified on this case only',build_s=builds,first_frame_s={a:r[0]['wall_s'] for a,r in arms.items()},
                changed_recordings=[dict(ordinal=r['ordinal'],before=r['recording_before'],after=r['recording_after'],wall_s=r['wall_s']) for r in arms['B'] if r['recording_before']!=r['recording_after']],
                warm_moving_frames=[f+2,f+3],warm_moving_s=warm,warm_median={a:median(v) for a,v in warm.items()},negative_controls=checks)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('jsonl',type=Path);p.add_argument('receipt',type=Path);a=p.parse_args()
    raw=a.jsonl.read_bytes(); rows=[json.loads(l) for l in raw.splitlines() if l.lstrip().startswith(b'{')]
    print(json.dumps(dict(receipt_sha256=hashlib.sha256(raw).hexdigest(),**audit(rows,json.loads(a.receipt.read_text())['returncode'])),indent=2,allow_nan=False))
