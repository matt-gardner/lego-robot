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


def test_native_stage_values_survive_DTO_transition_episode_JSON_exact(tmp_path):
    import json
    import numpy as np
    from types import SimpleNamespace
    from copy import deepcopy
    # Distinct signed/near-ULP values detect reordering, rounding, abs/clamp or
    # accidental env mixing. Counter semantics are not changed by persistence.
    deltas=[[.00000000000000013, .12345678901234567, .002, .003, .004, .005, .006],
            [.007, .008, .009, .010, .011, .012, .013]]
    episodes=[]
    for env in range(2):
        initial=dict(dt=.0005,tick=0,time=0.,joints=[0.]*6,
            poses=[[0.,0.,.01,1.,0.,0.,0.]],arm_poses=[],current_arm_contacts=[])
        ready=dict(identity=dict(package_version='0.4.0',native_sha256='pinned'),
                   mapping={'body_ids':[1]},state=initial,snapshot_sha256='snapshot')
        sim=SimpleNamespace(encode=lambda x:np.asarray(x))
        loop=module.WorkerLoop(ready,sim,['brick'],None,200,'brick',10)
        current=deepcopy(initial);current.update(tick=200,time=.1)
        grade=module.RetainedLiftGrade(['brick'],initial['poses'],'brick',10,[1]).update(current['poses'],[])
        response=dict(state=current,history=[{'executed_action':[env]*6}],grade=grade,
                      native_sha256='pinned',native_profile_delta_s=deltas[env])
        untouched=deepcopy(response)
        transition=loop.finish({'pre_tick':0},response)
        assert response==untouched
        assert transition['native_profile_delta_s']==deltas[env]
        assert list(transition['native_stage_delta_s'])==list(module.NATIVE_STAGE_NAMES)
        episodes.append(dict(env_id=env,transitions=loop.transitions))
    path=tmp_path/'live_input_training.json'
    module.atomic_json(path,{'episodes':episodes})
    decoded=json.loads(path.read_text())
    for env,episode in enumerate(decoded['episodes']):
        row=episode['transitions'][0]
        assert row['native_profile_delta_s']==deltas[env]
        assert [row['native_stage_delta_s'][name] for name in module.NATIVE_STAGE_NAMES]==deltas[env]


def test_state_view_has_no_dynamics_or_snapshot_api():
    view=module.StateView(dict(mapping={'body_names':['brick']},state=dict(
        dt=.0005,tick=200,time=.1,joints=[1]*6,poses=[[0]*7],arm_poses=[[0]*7])))
    assert view.tick==200 and view.dt==.0005
    assert view.joints()==[1]*6 and view.mapping()['body_names']==['brick']
    for name in ('step','control','reset','save'):
        with pytest.raises(AttributeError): getattr(view,name)
