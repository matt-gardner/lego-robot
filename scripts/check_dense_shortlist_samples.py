"""Bounded dataset-only acceptance samples: no policy, optimizer, physics step or new training-use decision."""
import argparse
import os
import time
from pathlib import Path
import numpy as np
import torch
from so101.control_model.dense_tape import read, write, sha
from so101.control_model.dense_wrist_provider import DenseProvider, verify_sample
from so101.control_model.simulation_dataset import EntityTrajectoryDataset


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('collection',type=Path);p.add_argument('robot',type=Path);p.add_argument('out',type=Path);p.add_argument('ids',nargs='+');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0' and torch.backends.mps.is_available()
    root=a.collection; cat=read(root/'collection.json'); rec=read(root/'staging-receipt.json'); assert sha(root/'collection.json')==rec['collection_sha256'] and sha(root/'normalization.json')==rec['normalization_sha256'] and sha(a.robot)==cat['robot_sha256']
    torch.set_num_threads(2);np.random.seed(701);provider=DenseProvider(first_hit_labels=True); ds=EntityTrajectoryDataset(root,50,4,normalization=read(root/'normalization.json'),excluded_sources=tuple(cat['validation_segments']),wrist_rgb_provider=provider); limits=np.array([j['range'] for j in read(a.robot)['joints']]); assert len(ds)==rec['eligible_starts']; results=[]
    try:
        for rid in a.ids:
            assert rid in rec['train_ids'];opts=[i for i,(e,f) in enumerate(ds.samples) if ds.episodes[e][1]['recording_id']==rid]; i=opts[len(opts)*2//3];t=time.monotonic();ev,sample=verify_sample(ds,i,provider,limits)
            result=dict(**ev,elapsed_seconds=time.monotonic()-t,shape=list(sample['images'].shape),task=cat['recordings'][rid]['command'],catalog_sha256=rec['collection_sha256'],split_sha256=rec['split_sha256'],normalization_sha256=rec['normalization_sha256'],label_method='first_hit',training_use=False,optimizer_steps=0)
            write(a.out/(rid+'.json'),result);results.append(rid);print('verified',rid,result['shape'],result['elapsed_seconds'],flush=True)
        write(a.out/'summary.json',dict(verified_ids=results,scope='dataset sample checks only; original four-image visible-gold contract; not alternate model validation'))
    finally:provider.close()
if __name__=='__main__':main()
