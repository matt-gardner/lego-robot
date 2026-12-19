import torch
from so101.train_entity_sim import supervised_loss_normalizers,supervised_loss_terms


def test_known_hidden_shape_has_gradient_unknown_shape_has_none():
    z=torch.zeros(1,2,1); target=torch.ones(1,2,1,5);pred=torch.zeros_like(target,requires_grad=True);mask=torch.tensor([[True]])
    batch=dict(action_is_pad=torch.zeros(1,2,dtype=torch.bool),future_visibility=z,future_center_valid=z,future_depth_m=z,future_depth_valid=z,future_box=target,future_shape_valid=torch.tensor([[[1.],[0.]]]))
    outputs=(torch.zeros(1,2,6),pred,z,z,None);norm=supervised_loss_normalizers(batch,mask,'cpu');l=supervised_loss_terms(outputs,batch,mask,'cpu',1.,1.,.1);l2=supervised_loss_terms(outputs,batch,mask,'cpu',1.,1.,.1,norm);torch.testing.assert_close(l['box_loss'],l2['box_loss']);l['box_loss'].backward();assert pred.grad[0,0,0,2:].abs().sum()>0 and pred.grad[0,1].abs().sum()==0
    batch.pop('future_shape_valid');assert supervised_loss_terms(outputs,batch,mask,'cpu',1.,1.,.1)['box_loss'].item()==0
