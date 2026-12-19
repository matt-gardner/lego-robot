"""Stage one named SIMULATED planner-command SFT phase; no grade edits, no optimizer imports."""
import argparse,sys,json
from so101.control_model.dense_tape import starts
from pathlib import Path
import numpy as np
from so101.control_model.dense_tape import read,write,sha
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.control_model.dense_wrist_provider import DenseProvider


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('data',type=Path);p.add_argument('run',type=Path);p.add_argument('--partial-future-geometry',action='store_true');a=p.parse_args();d=a.data.resolve();o=d/'outputs';run=a.run.resolve();repo=Path(__file__).resolve().parents[1];old=o/'entity-broad-task-decision-20261219-a/collection';cat=read(old/'collection.json'); assert sha(old/'collection.json')=='62753f44bb43f38a9f8367b8e186390c74586d1a3a7e8df17ba77e630c10d6ba';run.mkdir(exist_ok=False);c=run/'collection';c.mkdir();refs={};held=cat['validation_segments'];train=cat['train_segments'];specs=[('entity-simulated-planner-feasibility-20261219-b',train,4464),('entity-simulated-planner-held-20261219-a',held,3450)]
    for folder,sources,n in specs:
        report=read(o/folder/'summary.json');assert not report['errors'] and report['counts']['current_and_all_50']==n
        for s in sources:
            ep=Path(s);g=o/folder/(ep.parent.name+'.simulated-box-targets.json');mask=[all(b is not None for b in boxes) for boxes in read(g)['boxes']];rr=[json.loads(line) for line in (ep/'frames.jsonl').read_text().splitlines()];refs[s]=dict(eligible_offsets=[i for i in starts(rr,4,50) if mask[i] and (a.partial_future_geometry or all(mask[i:i+51]))])
    if a.partial_future_geometry:cat['future_geometry_policy']='mask_unrepresentable'
    cat.update(phase='simulated-planner-command-sft-v1',parent_catalog_sha256=sha(old/'collection.json'),simulated_amodal_segments=refs,qualification='synthetic full 2D command geometry from recorded state; separate current visibility, blind depth; not planner predictions');write(c/'collection.json',cat);write(c/'split.json',read(old/'split.json'))
    provider=DenseProvider();ds=EntityTrajectoryDataset(c,50,4,excluded_sources=tuple(held),current_rgb_only=True,wrist_rgb_provider=provider);norm=ds.normalization();write(c/'normalization.json',norm);val=EntityTrajectoryDataset(c,50,4,excluded_sources=tuple(train),current_rgb_only=True,normalization=norm,wrist_rgb_provider=provider);assert (len(ds),len(val))==((4878,3874) if a.partial_future_geometry else (4464,3450))
    ids=sorted({m['recording_id'] for _,m,_ in ds.episodes});vids=sorted({m['recording_id'] for _,m,_ in val.episodes});st=dict(collection_sha256=sha(c/'collection.json'),split_sha256=sha(c/'split.json'),normalization_sha256=sha(c/'normalization.json'),train_ids=ids,held_ids=vids,eligible_starts=len(ds),held_eligible=len(val),validation_rows_used_in_fit=0,provenance='simulated planner commands, not observation-derived or learned planner outputs');write(c/'staging-receipt.json',st)
    q=run/'simulated-phase.json';write(q,dict(schema='dense-simulated-planner-wrist-v1',**st,one_image_forward_sha256=sha(o/'entity-current-rgb-qualification-20261219-a/qualification.json'),one_image_forward_path=str(o/'entity-current-rgb-qualification-20261219-a/qualification.json'),frozen_manifest_sha256=cat['reserved20_manifest_sha256'],source_decision_path=str(old.parent/'task-decision.json'),source_audit_path=str(o/'entity-broad-split-audit-20261219-a/split-audit.json'),historical_use_path=str(o/'entity-live-qualified-20261219-b/collection/training-use.json'),source_decision_sha256=cat['decision_sha256'],source_audit_sha256=cat['split_audit_sha256']))
    # Choose the first seed in sequence whose unmodified actual sampler draws a NEW recording.
    oldids=set(read(o/'entity-live-qualified-20261219-b/collection/training-use.json')['recordings']);seed=61000
    while True:
        i,=ds.obstacle_balanced_indices(np.random.default_rng(seed),1,0.,.75);ei,idx=ds.samples[i];first=ds.episodes[ei][1]['recording_id']
        if first not in oldids:break
        seed+=1
    output=run/'training';base=d/'hf/hub/models--lerobot--smolvla_base/snapshots/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6';args=[sys.executable,'-m','so101.train_entity_sim','--collection',str(c),'--validation-split',str(c/'split.json'),'--dense-live-qualification',str(q),'--dense-current-rgb-only','--dense-first-hit-labels','--dense-wrist-graph-reuse','--output',str(output),'--training-state',str(output/'training_state.pt'),'--pretrained',str(base),'--device','mps','--history-steps','4','--depth-mode','blind','--trainable-scope','all','--batch-size','1','--micro-batch-size','2','--no-paired-batches','--supervised-validation-probe','--validation-interval','5','--checkpoint-interval','5','--steps','1000','--dense-segment-seconds','3000','--learning-rate','1e-5','--seed',str(seed)];env={'PYTHONPATH':str(repo/'src'),'HF_HOME':str(d/'hf'),'HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1','PYTORCH_ENABLE_MPS_FALLBACK':'0','SO101_LDRAW_SOURCE':str(d/'lego-canonical/pieces/source'),'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false'};write(run/'prepared.json',dict(argv=args,cwd=str(repo),env=env,max_seconds=3600,log_root=str(output)));print('staged',len(ds),len(ids),len(val),len(vids),'seed',seed,'first',first,flush=True)
if __name__=='__main__':main()
