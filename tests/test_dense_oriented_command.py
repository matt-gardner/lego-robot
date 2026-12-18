import cv2
import numpy as np
import pytest
from so101.dense_oriented_command import command_box, command_context
from so101.control_model.dataset import oriented_box_from_mask

@pytest.mark.parametrize('angle',[33.,-37.,0.,89.])
def test_rotated_mask_preserved_in_model_state(angle):
    mask=np.zeros((300,400),np.uint8)
    cv2.fillConvexPoly(mask,np.rint(cv2.boxPoints(((215.,147.),(76.,23.),angle))).astype('int32'),1)
    b=command_box(mask); cx,cy,major,minor,rad=b
    assert abs((np.rad2deg(rad)-angle+90)%180-90)<2 and major>=minor
    assert abs(major*500-77)<3 and abs(minor*500-24)<3
    cmd={'command_id':'c','scene_id':'s','source_timestamp':0.,'source_camera':'fixed_external','phrase':'grasp','entities':[{'role':'object','entity_id':'o','box_cxcywhr':b}]}
    context=command_context(cmd);np.testing.assert_allclose(context[:5],oriented_box_from_mask(mask)[:5],rtol=0,atol=1e-7);np.testing.assert_array_equal(context[5:], [0.,0.,0.,0.,0.,1.,0.]); assert abs(cx*400-215)<1 and abs(cy*300-147)<1

def test_absent_mask_cannot_create_entity():
    with pytest.raises(ValueError,match='visible'):command_box(np.zeros((12,8),np.uint8))
