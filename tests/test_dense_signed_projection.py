import numpy as np
import pytest
from so101.control_model.live_amodal import project,UnrepresentableProjection


def test_signed_behind_reflects_center_not_visibility_or_actor_depth():
    p=np.array([[.1,.1,-1.],[.2,.1,-1.],[.2,.3,-1.],[.1,.3,-1.]])
    def box(x):return project(x,np.zeros(3),np.eye(3),120,'object',signed=True)
    front=box(p);p[:,2]*=-1;behind=box(p)
    np.testing.assert_allclose(np.array(front[:2])+behind[:2],[1,1],atol=1e-6);np.testing.assert_allclose(front[2:],behind[2:],atol=1e-6)
    for depths in ([0,0,0,0],[-1,-1,1,1],[.0005]*4,[-.0005]*4):
        p[:,2]=depths
        with pytest.raises(UnrepresentableProjection):box(p)


def test_unknown_box_preserves_real_role_and_visibility_but_not_padding():
    import torch
    from types import SimpleNamespace
    from so101.control_model.modeling_entity_smolvla import EntityVLAFlowMatching
    model=SimpleNamespace(entity_config=SimpleNamespace(seen_command=False),vlm_with_expert=SimpleNamespace(embed_language_tokens=lambda t:t.float().unsqueeze(-1).expand(-1,-1,2)),entity_numeric_proj=torch.nn.Sequential(torch.nn.Linear(11,2,bias=False)),entity_norm=torch.nn.Identity())
    with torch.no_grad():model.entity_numeric_proj[0].weight.fill_(1.)
    role=torch.tensor([[[1],[2],[3]]]); boxes=torch.tensor([[[3.,-4.,0.,.9,.7]]*3]); mask=torch.tensor([[True,True,False]]);z=torch.zeros((1,3))
    def run(b,v):return EntityVLAFlowMatching._entity_embeddings(model,role,role>0,b,v,z,z,torch.zeros(1,3,3),mask)
    expected=torch.tensor([[[1.,1.],[2.,2.],[0.,0.]]]);torch.testing.assert_close(run(boxes,z),expected);torch.testing.assert_close(run(torch.zeros_like(boxes),z),expected)
    v=z.clone();v[0,0]=1;torch.testing.assert_close(run(boxes,v)-expected,torch.tensor([[[1.,1.],[0.,0.],[0.,0.]]]))
