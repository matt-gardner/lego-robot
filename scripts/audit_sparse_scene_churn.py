"""Read-only replay of consumed requests, never generates new training IDs or RGB.
Count opens, not hypothetical seconds; unconsumed prefetch is outside the trace.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


from so101.control_model.sparse_render_plan import plan_scene_groups


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);p.add_argument('--first',type=int,default=161);p.add_argument('--last',type=int,default=169);args=p.parse_args()
    steps={s['step']:s for s in json.loads(args.receipt.read_text())['steps']}
    lanes=defaultdict(list);batches=[];orders=[];reasons=Counter();rgb_s=Counter();cost=Counter();image_modes=Counter()
    for i in range(args.first,args.last+1):
        s=steps[i];rows=s['pile_windows'];labels=s['batch_live_samples'];assert len(rows)==len(labels)==32
        keys=[];tasks=Counter();builds=0
        for row,v in zip(rows,labels,strict=True):
            t=row['telemetry'];key=(row['pile_id'],t['static_sha256']);im,=v['images'];assert t['pile_sha256']==key[0] and im['source_frame']==row['source_frame_start'] and im['seed']==1108+im['source_frame'] and not im['fallback']
            mode=(t['binding'],im['render_mode'],im['recordings_before'],im['recordings_after']);tag='/'.join(map(str,mode));image_modes[tag]+=1;rgb_s[tag]+=im['render_seconds']
            tasks[row['sparse_task']]+=1;keys.append(key);lanes[t['pid']].append((t['begin'],key,row['producer_token'],t['binding']));builds+=t['binding']=='build'
        assert set(tasks.values())=={8} and len(tasks)==4 and builds==s['render_accounting']['scene_loads']
        orders.append(keys);batches.append(set(keys));cost.update({k:s['render_accounting'][k] for k in ('label_seconds','rgb_seconds','scene_load_seconds','graph_recordings','graph_rerecordings')});cost.update(fill_s=s['batch_fill_seconds'],step_s=s['step_seconds'])
    lr={}
    for capacity in (1,2,3,4,8):
        misses=0
        for series in lanes.values():
            kept=[];seen=set()
            for _,key,token,binding in sorted(series):
                if key not in kept:
                    misses+=1
                    if len(kept)==capacity:kept.pop(0)
                else:kept.remove(key)
                kept.append(key)
                if capacity==1 and binding=='build':reasons['first_on_pid' if key not in seen else 'return_on_pid']+=1
                seen.add(key)
        lr[capacity]=misses
    # Feasible grouped-bin construction for four independent one-scene lanes:
    # hold up to three cross-batch keys on their own lanes; the fourth and all
    # unpinned lanes can each stream any number of other groups. Schedule one
    # group per key, replacing the fourth lane as needed. No future inputs here.
    pins=sorted(set.intersection(*batches))[:3];group_opens=sum(len(b-set(pins)) for b in batches)+len(pins)
    lower_bound=sum(len(b) for b in batches)-sum(min(4,len(b&c)) for b,c in zip(batches,batches[1:]))
    resident=[None]*4;witness=[]
    for order,nxt in zip(orders,batches[1:]+[set()]):
        plan,n,resident=plan_scene_groups(order,resident,following=nxt);witness.append(n)
        assert sorted(i for lane in plan for i in lane)==list(range(len(order)))
    assert sum(witness)==lower_bound
    print(json.dumps(dict(grouped_witness_per_batch=witness,samples=sum(image_modes.values()),pids=len(lanes),distinct_global=len(set.union(*batches)),distinct_per_batch=[len(x) for x in batches],native=cost,image_modes=image_modes,rgb_worker_s=rgb_s,observed_build_reasons=reasons,lru_misses_per_lane_capacity=lr,grouped_no_carry=sum(map(len,batches)),grouped_three_common_pins_upper_bound=group_opens,common_pins=pins,grouped_four_resident_lower_bound=lower_bound),indent=2))


if __name__=='__main__':main()
