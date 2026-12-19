"""Read only matched completed-update logs; report measured throughput separately from RGB-call overlap."""
import argparse
import collections
from pathlib import Path
from so101.control_model.dense_tape import read,write


def overlap(spans):
    edges=sorted((t,delta) for a,b in spans for t,delta in ((a,1),(b,-1)));active=0;duration=collections.Counter();prev=edges[0][0];peak=0
    for t,delta in edges:
        duration[active]+=t-prev;active+=delta;peak=max(peak,active);prev=t
    return dict(peak_concurrent_calls=peak,seconds_at_concurrency=dict(duration))


def metrics(run):
    log=read(run/'training/sft_training.json');r=log['steps'];v=read(run/'validation_history.json');receipt=read(run/'checkpoint_receipt.json');assert read(run/'sync_status.json')['state']=='completed' and log['pile_consumed_cursor']==receipt['step']==10 and len(r)==10 and [x['step'] for x in v]==[5,10];assert all(x['set_id']=='274d03a05a722178daae8473add4606e8997a7d570b5f3d1ad1f073427ed46f4' for x in v);draws=[x['pile_producer'] for x in r];t=[x['telemetry'] for x in draws];a=[x['render_accounting'] for x in r];assert all(x['rgb_frames']==1 and x['label_calls']==51 and not x['fallback_frames'] for x in a);end=read(run/'sync_status.json')['elapsed_seconds'];span=r[-1]['segment_loop_wall_seconds'];return dict(mode=log['run_config']['pile_sampler']['mode'],parent=log['run_config']['pile_sampler']['weights_only_parent_sha256'],schedule=[(x['ordinal'],x['pile_id'],x['index'],x['worker_seed']) for x in draws],sample_identity=[(x['last_live_sample']['recording_sha256'],x['last_live_sample']['tick']) for x in r],panel=v,checkpoint=receipt['training_state_sha256'],updates=10,final_checkpoint_verified=True,unique_piles=len(set(x['pile_id'] for x in draws)),unique_pids=len(set(x['pid'] for x in t)),rgb_call_overlap=overlap([(x['rgb_begin'],x['rgb_end']) for x in t]),producer_overlap=overlap([(x['begin'],x['end']) for x in t]),scene_bindings=dict(collections.Counter(x['binding'] for x in t)),graph_counts={k:sum(x[k] for x in a) for k in ('graph_recordings','graph_rerecordings','warm_reuse_frames','scene_loads','scene_switches')},queue_fetch_s=[x['queue_wait_s'] for x in draws],peak_combined_bytes=max(x['memory']['peak_with_parent_bytes'] for x in t),min_available_bytes=min(x['memory']['min_available_bytes'] for x in t),pressure_levels=sorted({x['pressure_level'] for x in draws}),draw_things_observed=any(x['draw_things_observed'] for x in draws),end_to_end_s=end,end_to_end_updates_per_hour=36000/end,through_last_optimizer_s=span,through_last_optimizer_updates_per_hour=36000/span,step_seconds=[x['step_seconds'] for x in r])


def main():
    p=argparse.ArgumentParser();p.add_argument('serial',type=Path);p.add_argument('parallel',type=Path);p.add_argument('out',type=Path);a=p.parse_args();s,q=metrics(a.serial),metrics(a.parallel);assert s['mode']=='serial' and q['mode']=='parallel' and all(s[k]==q[k] for k in ('parent','schedule','sample_identity'));assert s['rgb_call_overlap']['peak_concurrent_calls']==1;report=dict(serial=s,parallel=q,end_to_end_speedup=s['end_to_end_s']/q['end_to_end_s'],through_last_optimizer_speedup=s['through_last_optimizer_s']/q['through_last_optimizer_s'],parallel_rgb_overlap_measured=q['rgb_call_overlap']['peak_concurrent_calls']>1);write(a.out,report);print({k:v for k,v in report.items() if k not in ('serial','parallel')})
if __name__=='__main__':main()
