"""Stage v3 at a completed predecessor boundary. All action-valid starts; compute signed/unknown geometry live."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from so101.control_model.dense_tape import read,write,sha,starts
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.control_model.dense_wrist_provider import DenseProvider


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('previous_monitor',type=Path);p.add_argument('run',type=Path);a=p.parse_args();source=a.source.resolve();prev=a.previous_monitor.resolve();run=a.run.resolve();repo=Path(__file__).resolve().parents[1];old=source/'collection';cat=read(old/'collection.json');assert sha(old/'collection.json')=='ae945c6c4f20999e8e690fa02cbd473e39f7e29ad2fbadc44d59cc51333fa002';status=read(prev/'sync_status.json');assert status['state']=='completed';rec=read(prev/'checkpoint_receipt.json');cur=rec['retained']['current'];w=prev/'verified_dense_states'/(cur['sha256']+'.pt');assert sha(w)==cur['sha256']==rec['training_state_sha256'] and cur['step']==read(prev/'training/sft_training.json')['steps'][-1]['step'];parent=dict(path=str(w),sha256=cur['sha256'],step=cur['step'],state_import='model parameters only; fresh optimizer/RNG/phase step')
    run.mkdir(exist_ok=False);c=run/'collection';c.mkdir();oldrefs=cat['simulated_amodal_segments'];refs={}
    for s in cat['successful_episodes']:
        rows=[json.loads(line) for line in (Path(s)/'frames.jsonl').read_text().splitlines()];refs[s]={'eligible_offsets':starts(rows,4,50)}
    cat.update(phase='simulated-signed-command-sft-v3',future_geometry_policy='mask_unrepresentable',weights_only_parent=parent,simulated_amodal_segments=refs,qualification='Live full 2D projective command; wholly negative depth is projectable but not measured visible; retain action and role on unknown geometry; no front/back or depth flag')
    write(c/'collection.json',cat);write(c/'split.json',read(old/'split.json'));norm=read(old/'normalization.json');write(c/'normalization.json',norm);assert sha(c/'normalization.json')==sha(old/'normalization.json') and sha(c/'split.json')==sha(old/'split.json')
    held=cat['validation_segments'];train=cat['train_segments'];provider=DenseProvider();ds=EntityTrajectoryDataset(c,50,4,normalization=norm,excluded_sources=tuple(held),current_rgb_only=True,wrist_rgb_provider=provider);val=EntityTrajectoryDataset(c,50,4,normalization=norm,excluded_sources=tuple(train),current_rgb_only=True,wrist_rgb_provider=provider);assert (len(ds),len(val))==(6733,5017)
    ids=sorted({m['recording_id'] for _,m,_ in ds.episodes});vids=sorted({m['recording_id'] for _,m,_ in val.episodes});st=dict(collection_sha256=sha(c/'collection.json'),split_sha256=sha(c/'split.json'),normalization_sha256=sha(c/'normalization.json'),train_ids=ids,held_ids=vids,eligible_starts=len(ds),held_eligible=len(val),validation_rows_used_in_fit=0,provenance='simulated signed planner commands, not planner predictions');write(c/'staging-receipt.json',st);q=run/'simulated-phase.json';write(q,dict(read(source/'simulated-phase.json'),schema='dense-simulated-signed-planner-wrist-v3',**{})|st)
    seed=61000
    while True:
        i,=ds.obstacle_balanced_indices(np.random.default_rng(seed),1,0.,.75);ei,idx=ds.samples[i];path,md,rows=ds.episodes[ei]
        if md['task']=='view' and idx not in oldrefs[str(path)]['eligible_offsets']:break
        seed+=1
    prepared=read(source/'prepared.json');argv=prepared['argv'];output=run/'training'
    for flag,v in [('--collection',c),('--validation-split',c/'split.json'),('--dense-live-qualification',q),('--output',output),('--training-state',output/'training_state.pt'),('--seed',seed)]:argv[argv.index(flag)+1]=str(v)
    prepared.update(cwd=str(repo),log_root=str(output));prepared['env']['PYTHONPATH']=str(repo/'src');write(run/'prepared.json',prepared);print('action starts train/held',len(ds),len(val),'seed',seed,'first',md['recording_id'],rows[idx]['tick'],'parent',cur)
if __name__=='__main__':main()
