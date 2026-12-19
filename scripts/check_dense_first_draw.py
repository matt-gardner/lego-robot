"""CPU-only preflight of the original sampler, not a read by a running trainer."""
import argparse
from pathlib import Path
import numpy as np
from so101.control_model.dense_tape import read, write, sha
from so101.control_model.simulation_dataset import EntityTrajectoryDataset


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('collection',type=Path);p.add_argument('historical_use',type=Path);p.add_argument('output',type=Path);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    root=a.collection;receipt=read(root/'staging-receipt.json');cat=read(root/'collection.json'); assert sha(root/'collection.json')==receipt['collection_sha256'] and sha(root/'split.json')==receipt['split_sha256'] and sha(root/'normalization.json')==receipt['normalization_sha256']
    assert not a.output.exists();ds=EntityTrajectoryDataset(root,50,4,normalization=read(root/'normalization.json'),excluded_sources=tuple(cat['validation_segments']),wrist_rgb_provider=object());rng=np.random.default_rng(a.seed)
    i,=ds.obstacle_balanced_indices(rng,1,0.,.75);e,f=ds.samples[i];path,md,rows=ds.episodes[e];old=read(a.historical_use)['recordings']
    out=dict(kind='sampler-preflight-not-an-update',collection_sha256=receipt['collection_sha256'],split_sha256=receipt['split_sha256'],seed=a.seed,batch_size=1,obstacle_probability=0.,focus_probability=.75,paired_batches=False,recording=md['recording_id'],recording_sha256=md['recording_sha256'],command=md['task'],sample_index=i,source_frame=rows[f]['source_frame'],tick=rows[f]['tick'],new_recording=md['recording_sha256'] not in old.values(),eligible_starts=len(ds))
    assert str(path) in cat['train_segments'] and str(path) not in cat['validation_segments'];write(a.output,out);print(out)
if __name__=='__main__':main()
