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
