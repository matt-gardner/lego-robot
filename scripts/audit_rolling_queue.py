"""CPU all-pile coverage proof. No renderer/optimizer or training claims."""
import argparse
from collections import Counter
from pathlib import Path
from so101.control_model.dense_tape import read,write
from so101.control_model.rolling_resident import Snapshot,RollingResident,digest,require


def main():
    p=argparse.ArgumentParser();p.add_argument('outputs',type=Path);p.add_argument('store',type=Path);p.add_argument('out',type=Path);a=p.parse_args();s=Snapshot(a.store,a.outputs);l=RollingResident(s);ids=[];commands=Counter();new=[];base=read(a.outputs/'original-entity-real-signed-v3-20261219-a/collection/collection.json');live={r['recording_sha256'] for r in base['recordings'].values() if set(r['segments'])<=set(base['train_segments'])}
    try:
        while batch:=l.take():
            for k,packet in batch:
                require(packet['window_id']==k and len(packet['trajectory'])==51 and len(packet['history'])==4 and packet['trajectory'][0]['source_frame']==int(k.split(':')[1]),'packet mismatch');ids.append(k);commands[packet['task']]+=1
                if k.split(':')[0] not in live:new.append(k)
            l.commit(l.last_step+1)
        tail=set(l.ready);queued=[k for d in l.drains for k in d['queued']];require(set(queued)==set(l.expected)==set(ids)|tail and len(queued)==len(set(queued)) and not tail.intersection(ids),'incomplete or duplicate enqueue/consumption')
        require(all(d['expected']==d['queued'] for d in l.drains),'undrained pile rotation');cp=l.checkpoint();before=set(l.expected);n=len(l.used);require(len(cp['committed'])==n,'checkpoint lost IDs');coverage=dict(cpu_only=True,revision=s.pin,data_offsets=len(s.data),selected=len(l.expected),complete_batches=n//32,consumed=n,queued=len(queued),uncommitted_tail=sorted(tail),piles=len(l.drains),lanes=sorted({d['slot'] for d in l.drains}),commands=dict(commands),unique_expanded_only_recordings=len({k.split(':')[0] for k in new}),drains=l.drains,committed_sha256=digest(ids),source_summary=read(s.root/'summary.json'))
        require(l.next_pass() and tail<=set(l.expected),'rollover discarded tail');coverage['next_pass_selected']=len(l.expected);coverage['all_tail_ids_carried']=True
    finally:l.close()
    r=RollingResident(s,cp)
    try:require(set(r.expected)==before and set(r.used)==set(ids),'restart changed obligations');require(r.take() is None and set(r.ready)==tail,'restart failed to regenerate exactly tail');coverage['recovery_exact']=True
    finally:r.close()
    write(a.out,coverage);print({k:v for k,v in coverage.items() if k not in ('drains','uncommitted_tail','source_summary')})
if __name__=='__main__':main()
