"""Read-only accounting of one complete prefix of a real broad trainer segment.
Usage: ... sft_training.json --first-step 6 --last-step 63. Model-side wall is an inclusive residual, not an accelerator timer.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from report_dense_sample_cost import report, require


def summarize(doc, first, last):
    sample=report(doc,first,last)
    rows=[r for r in doc['steps'] if first<=r['step']<=last]
    require([r['segment_completed_updates'] for r in rows]==list(range(1,len(rows)+1)),'range must start at actual segment boundary')
    vals=[r for r in doc['validation'] if first<=r['step']<last] # last optimizer row's loop clock is BEFORE validation of that step
    require(len({v['step'] for v in vals})==len(vals),'duplicate validation')
    n=len(rows);loop=rows[-1]['segment_loop_wall_seconds'];update=sum(r['step_seconds'] for r in rows);data=sum(r['data_seconds'] for r in rows)
    stages={k:sum(r['render_accounting'][k] for r in rows) for k in ('scene_load_seconds','rgb_seconds','label_seconds')}
    stages.update(other_data_s=data-sum(stages.values()),post_data_update_s=update-data)
    validation=sum(v['validation_wall_s'] for v in vals); other=loop-update-validation
    require(min(other,stages['other_data_s'],stages['post_data_update_s'])>=-1e-5,'negative accounting residual')
    counts={k:sum(r['render_accounting'][k] for r in rows) for k in ('scene_loads','scene_switches','label_calls','graph_recordings','graph_rerecordings','warm_reuse_frames','stock_frames','fallback_frames')}
    ids=[r['last_live_sample']['recording_sha256'] for r in rows]
    opportunities={}
    for capacity in (1,2,4):
        cache=[];hits=0
        for key in ids:
            if key in cache:cache.remove(key);hits+=1
            cache.insert(0,key);del cache[capacity:]
        opportunities[str(capacity)]=hits
    return dict(steps=[first,last],n=n,update_wall_s=update,loop_wall_s=loop,stages={k:dict(sum_s=x,mean_per_update_s=x/n,update_pct=x/update*100,loop_pct=x/loop*100) for k,x in stages.items()},
                validation_wall_s=validation,cold_validation_s=sum(v['validation_wall_s'] for v in vals if v['kind']=='cold_materialization'),other_loop_s=other,
                counts=counts,scene_retained=n-counts['scene_loads'],distinct_recordings=len(set(ids)),historical_lru_residence_opportunities_not_measurements=opportunities,
                data_time_median_s=sample['median_full_sample_s'],data_time_by_case=sample['by_case'],mps_driver_peak_bytes=max(r['mps_driver_allocated_bytes'] for r in rows),
                selected_rows_sha256=hashlib.sha256(json.dumps([rows,vals],sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('log',type=Path);p.add_argument('--first-step',required=True,type=int);p.add_argument('--last-step',required=True,type=int);a=p.parse_args();print(json.dumps(summarize(json.loads(a.log.read_bytes()),a.first_step,a.last_step),indent=2,allow_nan=False))
