from copy import deepcopy
from types import SimpleNamespace, MethodType
from unittest.mock import patch
import numpy as np
import mujoco as mj
import pytest
from so101.pathtrace_recordings import FrameRenderer
from so101.control_model.scene_update_probe import SceneUpdateProbe,ParameterCounter,instrument_update


class Params(dict):
    def update(self): self.updated=True


def fixture():
    class Transform:
        def __init__(self,matrix): self.matrix=matrix
        def __matmul__(self,points):return ('transformed',self.matrix.tolist(),points)
        @staticmethod
        def look_at(**kwargs):return ('camera',tuple(tuple(v) for v in kwargs.values()))
    mi=SimpleNamespace(Transform4f=Transform,ScalarTransform4f=Transform,Color3f=tuple)
    model=SimpleNamespace(geom_type=np.array([mj.mjtGeom.mjGEOM_MESH]*2),geom_matid=np.array([0,0]),mat_rgba=np.array([[.2,.3,.4,1.]]),
        geom_rgba=np.array([[.2,.3,.4,1.],[.2,.3,.4,1.]]),geom=lambda g:SimpleNamespace(name='mesh'),
        camera=lambda name:SimpleNamespace(id=0))
    profile=dict(table_roughness=.25,plastic_roughness=.09,plastic_ior=1.49,table_linear_rgb=[.4]*3)
    matrices=np.tile(np.eye(3).reshape(1,9),(2,1))
    positions=np.array([[0.,0.,0.],[1.,0.,0.]])
    data=SimpleNamespace(cam_xmat=np.eye(3).reshape(1,9),cam_xpos=np.array([[0.,0.,1.]]),
                         geom_xmat=matrices,geom_xpos=positions)
    renderer=SimpleNamespace(mi=mi,model=model,profile=profile,visible=[0,1],
        previous_materials={0:((.2,.3,.4),.09,1.49)},
        previous_transforms={g:np.concatenate((matrices[g],[0.,0.,0.])) for g in range(2)},
        device_meshes={0:('points0','normals0'),1:('points1','normals1')},scene_parameters=Params())
    renderer._update_scene=MethodType(FrameRenderer._update_scene,renderer)
    return renderer,data


def test_original_AST_preserved_and_CPU_dispatch_values_exact():
    baseline,data=fixture()
    candidate,_=fixture()
    dr=SimpleNamespace(make_opaque=lambda *args:None,ravel=lambda value:value)
    sync=[]
    probe=SceneUpdateProbe(lambda:sync.append('sync'))
    with patch.dict('sys.modules',{'drjit':dr}):
        baseline._update_scene(data)
        original=candidate._update_scene
        parameters=candidate.scene_parameters
        with probe.apply(candidate) as proof:
            assert proof['stripped_instrumented_AST_exact']
            candidate._update_scene(data)
        assert candidate._update_scene==original and candidate.scene_parameters is parameters
    assert candidate.scene_parameters==baseline.scene_parameters
    for geom in (0,1):np.testing.assert_array_equal(candidate.previous_transforms[geom],baseline.previous_transforms[geom])
    report=probe.snapshot()
    assert report['counts']['visible_geom_visits']==2
    assert report['counts']['material_dirty_geoms']==1
    assert report['counts']['unchanged_pose_geoms']==report['counts']['changed_pose_geoms']==1
    assert report['counts']['parameter_writes']==6
    assert report['counts']['writes_vertex_positions']==report['counts']['writes_vertex_normals']==1
    assert report['counts']['parameters_update_calls']==1 and sync==['sync']


def test_parameter_proxy_forwards_same_object_and_restores_after_failure():
    renderer,data=fixture()
    probe=SceneUpdateProbe(lambda:None)
    parameters=renderer.scene_parameters
    token=object()
    proxy=ParameterCounter(parameters,probe)
    proxy['any']=token
    assert parameters['any'] is token
    original=renderer._update_scene
    dr=SimpleNamespace(make_opaque=lambda *args:None,ravel=lambda value:value)
    def fail():raise RuntimeError('sentinel')
    parameters.update=fail
    with patch.dict('sys.modules',{'drjit':dr}):
        with pytest.raises(RuntimeError,match='sentinel'):
            with probe.apply(renderer):renderer._update_scene(data)
    assert renderer.scene_parameters is parameters and renderer._update_scene==original
    assert probe.stack==[]
