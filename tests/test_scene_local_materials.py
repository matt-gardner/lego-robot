"""CPU correctness of exact local material keys/bindings, no rendering or performance proxy."""
import unittest
import mitsuba as mi
import numpy as np
from so101.live_dense_photo import _roughplastic,_mesh


class Materials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):mi.set_variant('llvm_ad_rgb')
    def test_exact_spec_and_scene_lifetime(self):
        s=dict(type='roughplastic',alpha=.09,int_ior=1.49,diffuse_reflectance={'type':'rgb','value':[.25,.1,.6]})
        pool={};a=_roughplastic(s,pool)
        self.assertEqual(a.ptr,_roughplastic(dict(reversed(list(s.items()))),pool).ptr)
        for changed in ({'alpha':.1},{'int_ior':1.51},{'nonlinear':True},{'diffuse_reflectance':{'type':'rgb','value':[.25,.1,.60001]}},{'ext_ior':1.04}):
            self.assertNotEqual(a.ptr,_roughplastic({**s,**changed},pool).ptr)
        self.assertNotEqual(a.ptr,_roughplastic(s,{}).ptr)
        self.assertIs(_roughplastic(s,None,inline=True),s)
    def test_two_print_materials_and_native_mesh_bindings(self):
        p=dict(plastic_roughness=.09,plastic_ior=1.49);v=np.array([[[0,0,0],[1,0,0],[0,1,0]]]);pool={}
        cols=[(.1,.2,.3),(.8,.4,.1),(.1,.2,.3)]
        ms=[_mesh(str(i),v,np.array(c),p,pool) for i,c in enumerate(cols)]
        self.assertEqual(ms[0].bsdf().ptr,ms[2].bsdf().ptr);self.assertNotEqual(ms[0].bsdf().ptr,ms[1].bsdf().ptr)
        for m,c in zip(ms,cols):
            np.testing.assert_array_equal(np.asarray(m.faces_buffer()),[0,1,2]);np.testing.assert_allclose(np.asarray(m.attribute_buffer('vertex_color')).reshape(-1,3),[c,c,c]);self.assertEqual(m.face_count(),1)
