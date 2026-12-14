"""CPU structural checks; actual MPS/worker provenance is separate run evidence."""
import importlib.util
from pathlib import Path
import sys

import pytest
import torch

SCRIPTS = Path(__file__).parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
SPEC=importlib.util.spec_from_file_location('two_env',SCRIPTS/'profile_rust_two_env_training.py')
module=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_actor_batch_concatenates_rows_not_history():
    per_env=[]
    for env in range(2):
        images=[torch.full((1,3,2,2),10*env+h) for h in range(4)]
        masks=[torch.tensor([h%2==0]) for h in range(4)]
        per_env.append((images,masks,torch.full((1,5),env),torch.full((1,4,6),env)))
    result=module.combine_actor_inputs(per_env)
    assert len(result[0])==4
    for h in range(4):
        assert torch.equal(result[0][h][0:1],per_env[0][0][h])
        assert torch.equal(result[0][h][1:2],per_env[1][0][h])
        assert result[1][h].tolist()==[h%2==0,h%2==0]
    assert result[3].shape==(2,4,6)
    assert result[3][0].sum()==0 and result[3][1].sum()==24


def test_fresh_B2_noise_does_not_require_controller_persistent_noise():
    from types import SimpleNamespace
    calls=[]
    def sample_noise(shape,device):
        calls.append((shape,device))
        return torch.randn(shape,device=device)
    policy=SimpleNamespace(config=SimpleNamespace(chunk_size=50,max_action_dim=32),
                           model=SimpleNamespace(sample_noise=sample_noise))
    a=module.fresh_actor_noise(policy,torch.device('cpu'))
    b=module.fresh_actor_noise(policy,torch.device('cpu'))
    assert calls==[((2,50,32),torch.device('cpu'))]*2
    assert not torch.equal(a,b)


def test_state_view_has_no_dynamics_or_snapshot_api():
    view=module.StateView(dict(mapping={'body_names':['brick']},state=dict(
        dt=.0005,tick=200,time=.1,joints=[1]*6,poses=[[0]*7],arm_poses=[[0]*7])))
    assert view.tick==200 and view.dt==.0005
    assert view.joints()==[1]*6 and view.mapping()['body_names']==['brick']
    for name in ('step','control','reset','save'):
        with pytest.raises(AttributeError): getattr(view,name)
