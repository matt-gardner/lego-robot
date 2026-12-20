"""CPU-only replay against existing admitted step/pass metadata. No renderer or trainer."""
import argparse
from collections import Counter, defaultdict
import heapq
import json
from pathlib import Path
from statistics import median
from so101.control_model.resident_quota import ResidentQuota


def read(path):
    return json.loads(path.read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('run',type=Path); parser.add_argument('--step',type=int,default=170); args=parser.parse_args(); run=args.run
    argv=read(run/'prepared.json')['argv']; cat=read(Path(argv[argv.index('--collection')+1])/'collection.json'); log=read(run/'training/sft_training.json'); step=next(s for s in log['steps'] if s['step']==args.step); old=step['pile_windows']; epoch=old[0]['sparse_pass']; report=read(run/'training/sparse-pass-ids'/f'pass-{epoch}.json')
    assert report['canonical_intersection_rows']==0 and report['horizon_rows']==report['selected_starts']*50
    rows=[]; train=set(cat['train_segments']); binding=log['run_config']['pile_sampler']['index_binding_sha256']
    for path in cat['successful_episodes']:
        if path not in train: continue
        e=read(Path(path)/'episode.json'); assert e['split']=='train'; rec=cat['recordings'][e['recording_id']]; assert rec['recording_sha256']==e['recording_sha256']; p=rec['pile_sha256']; t=e['task']; offsets=cat['simulated_amodal_segments'][path]['eligible_offsets']; rows.extend([(p,t)]*len(offsets))
    assert len(rows)==report['original_eligible']; windows={i:rows[i] for p,ids in report['indices_by_pile'].items() for i in ids}; assert all(windows[i][0]==p for p,ids in report['indices_by_pile'].items() for i in ids); assert Counter(t for p,t in windows.values())==report['selected_by_command']; assert all(windows[r['index']]==(r['pile_id'],r['sparse_task']) for r in old)
    prof=defaultdict(list); binds=defaultdict(list)
    for r in old:
        s=r['telemetry']; prof[r['sparse_task']].append(s['end']-s['begin']-s['bind_seconds']); binds[s['binding']].append(s['bind_seconds'])
    sim=ResidentQuota(windows,binding,epoch,step['ordinal_start']); active=[]; now=0.; prev={}; first=None; count=0
    while True:
        for slot in range(4):
            if slot in sim.pending: continue
            ticket=sim.issue(slot)
            if not ticket: continue
            p,t=windows[ticket[1]]; changed=prev.get(slot)!=p; prev[slot]=p
            # Only a sensitivity estimate: median measured per-task rendering plus binding time.
            sec=median(prof[t])+median(binds['build'] if changed else binds['resident']); heapq.heappush(active,(now+sec,slot,ticket))
        if not active: break
        now,slot,ticket=heapq.heappop(active); sim.complete(slot,ticket); ids=sim.batch()
        if ids:
            assert len(ids)==len(set(ids))==32 and Counter(windows[i][1] for i in ids)==dict.fromkeys(prof,8); ledger=sim.commit(ids); assert ResidentQuota(windows,binding,epoch,step['ordinal_start'],ledger).ledger()==ledger
            if first is None: first=dict(estimated_seconds=round(now,2),pile_loads=sim.loads,unique_piles=len(set(windows[i][0] for i in ids)),cursor=ledger['cursor'])
            count+=1
    assert count==min(report['selected_by_command'].values())//8 and sim.peak<=32
    print(json.dumps(dict(step=args.step,pass_number=epoch,measured_fill=step['batch_fill_seconds'],measured_builds=len(binds['build']),measured_bindings={k:len(v) for k,v in binds.items()},modeled_first=first,max_queue_plus_inflight=sim.peak,completed_batches=count,wall_time_measured=False),indent=2))

if __name__=='__main__': main()
