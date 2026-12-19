"""Version the selected visible-gold candidate collection and fit only its training normalization. No use receipt or launch command."""
import argparse
from pathlib import Path
from collections import Counter
from so101.control_model.dense_tape import read, write, sha
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.control_model.dense_wrist_provider import DenseProvider


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('decision','audit','original','out'):p.add_argument(k,type=Path)
    p.add_argument('indices',nargs='+',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    old=read(a.original); decision=read(a.decision);audit=read(a.audit); audited={r['id']:r for r in audit['records']}; assert audit['old_collection_sha256']==sha(a.original)
    selected=set(decision['shortlist']);train=list(old['train_segments']);held=list(old['validation_segments']); meta=dict(old['recordings']); additional=[]
    for idx in a.indices:
        assert audit['input_sha256'][str(idx)]==sha(idx)
        for r in read(idx)['rows']:
            rid=r['id']
            if rid not in selected:continue
            v=r.get('provenance',r.get('source_provenance')); assert rid not in meta and v['recording_sha256']==audited[rid]['recording_sha256'];paths=r['segments'];assert [sha(Path(ep)/'frames.jsonl') for ep in paths]==audited[rid]['segment_frame_digests']
            train.extend(paths);additional.append(rid);meta[rid]=dict(group=v['family'],command=r['command'],segments=paths,recording_sha256=v['recording_sha256'],original_grade=v,pile_sha256=v['pile_sha256'],snapshot_sha256=v['snapshot_sha256'])
    assert len(set(train+held))==len(train)+len(held) and set(additional)==selected
    write(a.out/'collection.json',dict(kind=old['kind'],status='complete',qualification='staged for live consumer qualification; no new training-use receipt',successful_episodes=train+held,train_segments=train,validation_segments=held,recordings=meta,reserved20_manifest_sha256=old['reserved20_manifest_sha256'],reserved20_raw_entries=old['reserved20_raw_entries'],robot_sha256=old['robot_sha256'],unavailable_validation_only=old['unavailable_validation_only'],decision_sha256=sha(a.decision),split_audit_sha256=sha(a.audit)))
    write(a.out/'split.json',dict(training={'all':train},validation=held)); provider=DenseProvider(first_hit_labels=True)
    dataset=EntityTrajectoryDataset(a.out,50,4,excluded_sources=tuple(held),wrist_rgb_provider=provider)
    train_ids=sorted({m['recording_id'] for _,m,_ in dataset.episodes});assert {r for r in train_ids if not audited[r]['from_historical_five']}==selected
    assert all(str(s) in train for s,_,_ in dataset.episodes) and len(dataset)==sum(audited[r]['eligible_starts'] for r in train_ids)
    norm=dataset.normalization(); panel=EntityTrajectoryDataset(a.out,50,4,normalization=norm,excluded_sources=tuple(train),wrist_rgb_provider=provider);assert panel.normalization()==norm and all(str(s) in held for s,_,_ in panel.episodes)
    write(a.out/'normalization.json',norm);receipt=dict(status='candidate-data-only; no live render, forward, gradient or approval implied',collection_sha256=sha(a.out/'collection.json'),split_sha256=sha(a.out/'split.json'),normalization_sha256=sha(a.out/'normalization.json'),train_ids=train_ids,commands=dict(Counter(audited[r]['command'] for r in train_ids)),families=len({audited[r]['seed'] for r in train_ids}),train_segments=len(train),eligible_starts=len(dataset),held_segments=len(held),held_ids=sorted({m['recording_id'] for _,m,_ in panel.episodes}),normalization_rows=sum(len(rows) for _,_,rows in dataset.episodes),validation_rows_used_in_fit=0)
    write(a.out/'staging-receipt.json',receipt);print(receipt)
if __name__=='__main__':main()
