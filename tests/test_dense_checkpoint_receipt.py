import hashlib
import importlib.util
import json
from pathlib import Path
import pytest
import torch

spec=importlib.util.spec_from_file_location('checkpoint_receipt',Path(__file__).parents[1]/'scripts/publish_entity_checkpoint_receipt.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)


def save_atomic(s,p):
    tmp=p.with_suffix('.tmp');torch.save(s,tmp);tmp.replace(p)


def test_publish_binds_bytes_step_and_last_live_sample(tmp_path):
    p=tmp_path/'training/training_state.pt';p.parent.mkdir();rid='test-row'; h='a'*64
    s=dict(step=1,model={'weight':torch.tensor([2.])},rng={'backend':'mps'},optimizer={'state':{0:{'step':torch.tensor(1.)}}},log={'run_config':{'dense_data_identity':{'collection_sha256':'test'}},'steps':[{'step':1,'last_live_sample':{'row':rid,'recording_sha256':h,'tick':120},'action_head_max_delta':1e-4}]})
    torch.save(s,p);r=mod.publish(tmp_path);assert r['training_state_sha256']==hashlib.sha256(p.read_bytes()).hexdigest()
    assert r['adam_state_count']==r['saved_model_tensor_count']==1 and r['last_live_sample']['recording_sha256']==h
    assert mod.publish(tmp_path)==r
    s['optimizer']['state'][0]['step']=torch.tensor(0.);save_atomic(s,p)
    with pytest.raises(ValueError,match='Adam slot'):mod.publish(tmp_path)
    assert json.loads((tmp_path/'checkpoint_receipt.json').read_text())==r
    s['optimizer']['state'][0]['step']=torch.tensor(1.);s['log']['steps'][-1]['action_head_max_delta']=0;save_atomic(s,p)
    with pytest.raises(ValueError,match='dense sample'):mod.publish(tmp_path)
    pins=tmp_path/'verified_dense_states';first=pins/(r['training_state_sha256']+'.pt')
    assert hashlib.sha256(first.read_bytes()).hexdigest()==r['training_state_sha256']
    prev=r
    for n in (5,10,10):
        s['step']=s['log']['steps'][-1]['step']=n;s['optimizer']['state'][0]['step']=torch.tensor(float(n));s['log']['steps'][-1]['action_head_max_delta']=1e-4
        s['log']['status']='completed' if prev['step']==n else 'training'
        save_atomic(s,p);cur=mod.publish(tmp_path); retained=cur['retained']
        assert retained['current']=={'step':n,'sha256':cur['training_state_sha256']}
        expect=prev['retained']['fallback' if prev['step']==n else 'current'];assert retained['fallback']==expect
        assert {f.stem for f in pins.glob('*.pt')}=={expect['sha256'],cur['training_state_sha256']}
        assert torch.load(pins/(expect['sha256']+'.pt'),weights_only=False)['step']==expect['step']
        prev=cur
