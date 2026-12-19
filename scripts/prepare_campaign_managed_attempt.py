"""Prepare the original managed trainer against actual expanded inputs; leave production gates intact."""
import argparse
from pathlib import Path
from so101.control_model.dense_tape import read,write,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('outputs',type=Path);p.add_argument('run',type=Path);a=p.parse_args();d=a.outputs;run=a.run;parent=d/'original-entity-real-ready-shuffle-20261219-a';c=d/'entity-campaign-sources-20261219-a/collection';q=d/'entity-campaign-functional-20261219-a/functional-receipt.json';receipt=read(q);assert receipt['updates']==0 and receipt['parent_sha256']==read(parent/'checkpoint_receipt.json')['training_state_sha256'];assert read(parent/'sync_status.json')['state']=='completed';assert sha(c/'collection.json')==read(q.parent/'structural.json')['catalog_sha256'];spec=read(parent/'prepared.json');args=spec['argv'];assert args[1:3]==['-m','so101.train_entity_sim'] and '--benchmark-only-allow-unadmitted' not in args;run.mkdir(exist_ok=False)
    for flag,val in [('--collection',c),('--validation-split',c/'split.json'),('--dense-live-qualification',q),('--dense-pile-parent',parent),('--output',run/'training'),('--training-state',run/'training/training_state.pt'),('--batch-size',32),('--micro-batch-size',32)]:args[args.index(flag)+1]=str(val)
    spec['log_root']=str(run/'training');write(run/'prepared.json',spec);write(run/'intended-lineage.json',dict(weights_only_sha256=receipt['parent_sha256'],parent_step=receipt['parent_step'],optimizer='fresh; no optimizer import',expected_task_counts=dict(view=8,grasp=8,place=8,push=8),catalog_sha256=sha(c/'collection.json'),functional_receipt_sha256=sha(q)))
if __name__=='__main__':main()
