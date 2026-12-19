"""Instantiate a versioned signed input catalog on CPU, preserving all prior decisions and fixed held cohort. No invented admissions."""
import argparse,collections,json
from pathlib import Path
from so101.control_model.dense_tape import read,write,sha,starts
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.control_model.pile_window_schedule import WindowSchedule
from so101.control_model.sparse_windows import SparsePass
from select_dense_task_evidence import classify


def main():
    p=argparse.ArgumentParser();p.add_argument('outputs',type=Path);p.add_argument('src',type=Path);p.add_argument('dest',type=Path);a=p.parse_args();d=a.outputs;dest=a.dest;dest.mkdir(exist_ok=False);prev=d/'original-entity-real-signed-v3-20261219-a/collection';c=read(prev/'collection.json');hold=c['validation_segments'];orig=read(a.src/'converted-source-index.json');sources={r['recording_sha256']:r for r in read(a.src/'sources.json')};prevdec={r['recording_sha256']:r for r in read(d/'entity-broad-task-decision-20261219-a/task-decision.json')['rows']};rec={k:v for k,v in c['recordings'].items() if set(v['segments'])<=set(hold)};offs={k:c['simulated_amodal_segments'][k] for k in hold};train=[];evidence=[];places=[]
    for r in orig['rows']:
        h=r['sha256'];src=sources[h];raw=Path(src['packet']);assert not src['holdout_excluded'] and src['source_admission'] is not False and h==sha(raw/'episode.npz');rid=r['id'];decision=prevdec.get(h)
        if decision is None:
            try:decision=classify(dict(**{k:src[k] for k in ('id','seed','command','recording_sha256','original_success','catalog_status')},strict_behavior=src['behavior_confirmed_any'],eligible_starts=r['starts'],from_historical_five=False,review_designation=src.get('review_only')),raw)
            except (KeyError,AssertionError,FileNotFoundError,TypeError) as exc:decision=dict(reasons=['original case evidence unavailable or schema not yet mapped: '+type(exc).__name__+': '+str(exc)],usable_for_live_qualification=False)
        e=dict(id=rid,hash=h,command=r['task'],source=src['packet'],date=src['progress_date'],original_grade=src['energy_checks'],behavior_confirmed=True,explicit_source_withholding=src['source_admission'] is False,existing_use=src['status']=='active',case_review=decision);evidence.append(e)
        for path in r['segments']:
            p=Path(path);md=read(p/'episode.json');assert md['recording_sha256']==h and md['split']=='train' and sha(p/'frames.jsonl')==md['frames_sha256'];rows=[json.loads(line) for line in (p/'frames.jsonl').read_text().splitlines()];ix=starts(rows,4,50);assert len(ix)==md['eligible_starts'];offs[path]=dict(eligible_offsets=ix);train.append(path)
        rec[rid]=dict(group=src['family'],command=r['task'],segments=r['segments'],recording_sha256=h,pile_sha256=src['pile_sha256'],snapshot_sha256=src['snapshot_sha256'],original_grade=src['energy_checks'])
    c.update(phase='signed-campaign-sparse-inputs-v1',qualification='CPU loader membership, not a GPU-use receipt',train_segments=train,successful_episodes=train+hold,recordings=rec,simulated_amodal_segments=offs);c.pop('weights_only_parent',None);write(dest/'collection.json',c);write(dest/'split.json',dict(training={'all':train},validation=hold));norm=read(prev/'normalization.json');write(dest/'normalization.json',norm);assert sha(dest/'normalization.json')==sha(prev/'normalization.json');ds=EntityTrajectoryDataset(dest,50,4,normalization=norm,excluded_sources=tuple(hold),wrist_rgb_provider=lambda *_:None,current_rgb_only=True);ids={e['recording_id'] for _,e,_ in ds.episodes};assert ids=={r['id'] for r in orig['rows']};write(dest/'case-evidence.json',evidence);write(dest/'loader-receipt.json',dict(cpu_only=True,eligible=len(ds),records=len(ids),by_task=dict(collections.Counter(e['command'] for e in evidence)),catalog_sha256=sha(dest/'collection.json'),split_sha256=sha(dest/'split.json'),normalization_sha256=sha(dest/'normalization.json'),held_manifest_unchanged=c['reserved20_manifest_sha256'],original_task_rubric_passing_or_existing_use=sum(e['existing_use'] or e['case_review']['usable_for_live_qualification'] for e in evidence)));print(read(dest/'loader-receipt.json'))
if __name__=='__main__':main()
