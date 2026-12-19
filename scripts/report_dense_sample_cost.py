"""Read actual trainer telemetry, never time/simulate a sample. Batch size 1 only.

One row requires one real current wrist image, full render accounting and the
sample's original current + future label counts. Older four-image/partial rows
are not convertible to one-image costs. Input may be a resumed multi-run log;
select an explicit contiguous step range from one verified source/configuration.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def report(doc,first,last):
    require(first>0 and last>=first,'invalid step range')
    rows=[r for r in doc['steps'] if first<=r['step']<=last]
    require([r['step'] for r in rows]==list(range(first,last+1)),'missing/duplicate selected steps')
    result=[]
    for r in rows:
        require(r['batch_size']==1,'batch data_seconds is not an individual sample duration')
        s=r['last_live_sample'];ims=s['images']
        require(len(ims)==1,'not a one-current-image sample')
        im=ims[0];require(im['tick']==s['tick'] and im['source_frame']+1==s['first_target_frame'],'RGB not the current observation')
        require(im['seed']==1108+im['source_frame'] and not im['fallback'],'wrong seed or fallback')
        a=r['render_accounting'];require(a['samples']==a['rgb_frames']==1 and a['fallback_frames']==0 and a['recording_ids']==[s['row']],'inconsistent full-update accounting')
        n_labels=s['last_target_frame']-s['first_target_frame']+2
        require(n_labels>=2 and n_labels==s['label_calls']+s['cached_label_frames'] and s['label_calls']==a['label_calls'],'label horizon mismatch')
        mode=im['render_mode'];b=im['recordings_before'];e=im['recordings_after']
        require((mode=='stock' and b is None and e is None) or (mode=='record' and 0<=b<e) or (mode=='reuse' and 0<b==e),'bad graph record/reuse evidence')
        require(a['stock_frames']==int(mode=='stock') and a['warm_reuse_frames']==int(mode=='reuse') and a['scene_loads']==int(s['scene_changed']),'bad per-update counts')
        require(not s['scene_switched'] or s['scene_changed'],'switched scene without load')
        for x,y in [('rgb_seconds',im['render_seconds']),('scene_load_seconds',s['scene_load_seconds']),('label_seconds',s['label_seconds'])]:
            require(math.isfinite(a[x]) and a[x]>=0 and math.isclose(a[x],y,rel_tol=0,abs_tol=1e-6),'per-frame/sample accounting drift: '+x)
        prep=r['data_seconds']; subtotal=a['rgb_seconds']+a['label_seconds']+a['scene_load_seconds']
        require(math.isfinite(prep) and prep+1e-6>=subtotal,'stage sum exceeds measured sample interval')
        result.append(dict(step=r['step'],recording=s['row'],frame=im['source_frame'],mode=mode,scene_changed=s['scene_changed'],scene_switched=s['scene_switched'],
                           labels_computed=s['label_calls'],labels_cached=s['cached_label_frames'],full_data_seconds=prep,scene_s=a['scene_load_seconds'],
                           labels_s=a['label_seconds'],rgb_s=a['rgb_seconds'],unattributed_remainder_s=prep-subtotal))
    groups={}
    for row in result:
        name=('scene_load' if row['scene_changed'] else 'retained_scene')+'_'+row['mode']
        groups.setdefault(name,[]).append(row['full_data_seconds'])
    return dict(boundary='actual batch-1 data_seconds: step start through selection, dataset sample assembly and collation; excludes model forward/backward',
                observed_samples=len(result),median_full_sample_s=median(r['full_data_seconds'] for r in result),
                by_case={k:dict(n=len(v),median_s=median(v),min_s=min(v),max_s=max(v)) for k,v in groups.items()},samples=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('log',type=Path);p.add_argument('--first-step',required=True,type=int);p.add_argument('--last-step',required=True,type=int)
    a=p.parse_args();raw=a.log.read_bytes();print(json.dumps(dict(receipt_sha256=hashlib.sha256(raw).hexdigest(),**report(json.loads(raw),a.first_step,a.last_step)),indent=2,allow_nan=False))
