"""One read-only live training-loss check. No optimizer, no stored image inputs."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from transformers import AutoTokenizer
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS,OBS_LANGUAGE_ATTENTION_MASK
from so101.dense_live_training import DenseLiveTrainingDataset
from so101.live_dense_photo import RecordedPhotoRenderer


def main():
    p=argparse.ArgumentParser();p.add_argument('episode',type=Path);p.add_argument('timing',type=Path);p.add_argument('receipt',type=Path);a=p.parse_args(); t0=time.monotonic();torch.set_num_threads(2);torch.manual_seed(7)
    def audit(event,args):
        if event=='open' and isinstance(args[0],str) and args[0].lower().endswith(('.png','.jpg','.jpeg','.mp4','.webp','.parquet')):raise RuntimeError('stored image input forbidden: '+args[0])
    sys.addaudithook(audit); render=RecordedPhotoRenderer.open(a.episode);ds=DenseLiveTrainingDataset(a.episode,a.timing,render); positions=[ds.source_ticks.index(int(ds.idx[i])) for i in [68,330]]; batch=next(iter(torch.utils.data.DataLoader(ds,batch_sampler=[positions],num_workers=0))); assert len(ds.audit)==2 and len({x['wrist_sha256'] for x in ds.audit})==2 and len({x['source_sha256'] for x in ds.audit})==1
    for n,record in enumerate(ds.audit):
        for camera,k in [('camera1','wrist_sha256'),('camera2','source_sha256')]:
            pix=(batch['observation.images.'+camera][n].permute(1,2,0)*255).round().to(torch.uint8).contiguous().numpy(); assert hashlib.sha256(pix.tobytes()).hexdigest()==record[k]
        start=record['tick']; real=record['real_actions']; np.testing.assert_array_equal(batch['action'][n,:real].numpy(),ds.actions[start:start+real]); assert start+real<=record['end_exclusive']
    # Normalize only with measured retained data from this pilot TRAIN family. Never use held-out rows.
    raw_state=np.stack([np.r_[ds.q[t],ds.dq[t],ds.prior[t] if ds.valid[t] else np.zeros(6),float(ds.valid[t]),ds.context] for t in ds.source_ticks]).astype(np.float32); raw_action=ds.actions[ds.source_ticks];
    for key,arr in [('observation.state',raw_state),('action',raw_action)]:
        mean=arr.mean(0);std=np.maximum(arr.std(0),1e-4); normdims=(18 if key=='observation.state' else 6); batch[key][...,:normdims]=(batch[key][...,:normdims]-torch.tensor(mean[:normdims]))/torch.tensor(std[:normdims]);
    result={'tested_indices':positions,'render_calls':ds.audit,'grounding':render.grounding,'policy_box':ds.context.tolist(),'source_recording':str(a.episode),'raw_state_shape':list(batch['observation.state'].shape),'action_shape':list(batch['action'].shape),'live_batch_seconds':time.monotonic()-t0,'stored_images_read':False,'optimizer_steps':0,'loss_forward_complete':False}; a.receipt.write_text(json.dumps(result,indent=2)); print('Live batch verified',result['live_batch_seconds'],flush=True)
    del ds,render; gc.collect(); hub=Path('/mnt/dockyard/lego-robot-data/hf/hub');weights=next((hub/'models--lerobot--smolvla_base/snapshots').glob('*/model.safetensors')).parent;vlm=next((hub/'models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots').glob('*/tokenizer.json')).parent
    cfg=SmolVLAConfig.from_pretrained(str(weights));cfg.device='cpu';cfg.vlm_model_name=str(vlm);cfg.load_vlm_weights=False;cfg.input_features={'observation.state':PolicyFeature(FeatureType.STATE,(31,)),'observation.images.camera1':PolicyFeature(FeatureType.VISUAL,(3,240,320)),'observation.images.camera2':PolicyFeature(FeatureType.VISUAL,(3,300,400))};cfg.empty_cameras=0
    model=SmolVLAPolicy.from_pretrained(str(weights),config=cfg,local_files_only=True).to('cpu').train(); tokenizer=AutoTokenizer.from_pretrained(str(vlm),local_files_only=True); tokens=tokenizer([s+'\n' for s in batch['task']],return_tensors='pt',padding=True); batch[OBS_LANGUAGE_TOKENS]=tokens.input_ids;batch[OBS_LANGUAGE_ATTENTION_MASK]=tokens.attention_mask.bool()
    with torch.no_grad():loss,_=model(batch)
    assert loss.ndim==0 and torch.isfinite(loss); result.update(loss_forward_complete=True,model_weights=str(weights),training_loss=float(loss),elapsed_seconds=time.monotonic()-t0);a.receipt.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
