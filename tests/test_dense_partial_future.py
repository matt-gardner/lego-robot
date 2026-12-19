from types import SimpleNamespace
import numpy as np
import torch
import pytest
from so101.control_model.live_amodal import LiveAmodal,UnrepresentableProjection
from so101.train_entity_sim import supervised_loss_terms


def test_future_geometric_miss_does_not_hide_other_role_or_current_failure():
    g=LiveAmodal.__new__(LiveAmodal);g.hull=np.array([[0,0,-1],[.1,0,-1],[.1,.1,-1],[0,.1,-1]])
    g.disk=g.hull+[0,0,2];pose=np.array([0,0,0,1,0,0,0]);s=SimpleNamespace(_bodies=pose.reshape(1,1,7),_links=pose.reshape(1,1,7),target_index=0,_rig={'camera':{'link':0,'pos':np.zeros(3),'rot':np.eye(3)},'wrist_fovy':61})
    with pytest.raises(UnrepresentableProjection):g.boxes(s,0)
    obj,dest=g.boxes(s,0,allow_missing=True);assert obj is not None and dest is None
    g.disk[:]=np.nan
    with pytest.raises(ValueError,match='Nonfinite'):g.boxes(s,0,allow_missing=True)


def test_missing_future_geometry_keeps_action_and_visibility_gradient():
    shape=(1,2,2);z=torch.zeros(shape);known=torch.tensor([[[1,0],[0,1]]],dtype=torch.float32)
    batch=dict(action_is_pad=torch.tensor([[False,False]]),future_visibility=z,future_center_valid=known,future_depth_m=z,future_depth_valid=z,future_box=torch.ones(*shape,5),future_shape_valid=known)
    pred=torch.zeros(*shape,5,requires_grad=True);vis=torch.zeros(shape,requires_grad=True);act=torch.ones(1,2,6,requires_grad=True)
    loss=supervised_loss_terms((act,pred,z,vis,None),batch,torch.ones(1,2,dtype=torch.bool),'cpu',1.,1.,.1)['loss'];loss.backward()
    assert (act.grad!=0).all() and (vis.grad!=0).all()
    assert (pred.grad[known==0]==0).all() and (pred.grad[known==1]!=0).all()
