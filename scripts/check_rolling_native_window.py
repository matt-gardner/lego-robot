"""One native worker; no model, optimizer or training writes."""
from pathlib import Path
from so101.control_model.dense_tape import read
from so101.control_model.dense_render_request import CATALOG
from so101.control_model.dense_render_pool import DenseRenderPool
from so101.control_model.pile_training_loader import DatasetBridge
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.control_model.rolling_native_admission import admit

def main():
    store=Path(CATALOG).parents[2]/'resident-rolling-v1';root=store/'revisions'/read(store/'CURRENT.json')['revision'];admit(root);c=read(root/'collection.json');old=read(CATALOG);ds=EntityTrajectoryDataset(root,50,4,normalization=read(root/'normalization.json'),excluded_sources=c['validation_segments'],wrist_rgb_provider=object(),current_rgb_only=True);idx=next(i for i,(ei,f) in enumerate(ds.samples) if ds.episodes[ei][1]['recording_id'] not in old['recordings']);e=ds.episodes[ds.samples[idx][0]][1];p=c['recordings'][e['recording_id']]['pile_sha256'];print('preflight',e['recording_id'],len(ds),flush=True)
    with DenseRenderPool(nslots=1,catalog=root/'collection.json') as pool:
        b=DatasetBridge(ds,pool);b.queue_uint8=True;b.submit(0,1,idx,p,12);row=b.receive(0,300);print('live_sample',e['recording_id'],row['sample']['images'].shape,row['sample']['actions'].shape,row['last']['images'],flush=True)
if __name__=='__main__':main()
