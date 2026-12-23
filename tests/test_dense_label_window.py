"""Exercise the complete owner path without claiming CPU stand-ins are rendered RGB."""
from types import SimpleNamespace
import numpy as np
import pytest
from so101.control_model.dense_render_owner import Owner
from so101.control_model.dense_wrist_provider import DenseProvider


class Scene:
    _profile={'seed':1108}
    target_index=0
    target_part='test'
    goal=None
    def __init__(self):self.stamp=1;self.frames=[];self.images=[]
    def wrist_label_window(self,frames):return [self.label(f) for f in frames]
    def label(self,f):
        self.frames.append(f);v=float(f%3!=0);x=self.stamp+.001*f
        return dict(command_roles=['object'],command_visibility=[v],command_depth_m=[v*x],command_depth_valid=[v],command_center_valid=[v],**({'visible_mask_sha256':[str(f)]} if self.audit_masks else {}))
    trace_graph=SimpleNamespace(n_recordings=1)
    def start_wrist(self,f):self.started=f
    def render_wrist(self,f):
        assert self.started==f
        self.images.append(f);return np.full((240,320,3),len(self.images),np.uint8)


class StubOwner(Owner):
    def __init__(self):
        self.p=DenseProvider(simulated_command=True,signed_geometry=True);self.p.scene=Scene();self.p.guard=lambda:None
        self.p.amodal=SimpleNamespace(sights=lambda scene,f:[(0.,0.,.1,0.,0.,1.,0.,0.,0.)],boxes=lambda scene,f,**kw:[None if f%2 else (scene.stamp+.1,0.,0.,0.,0.)]);self.admit=SimpleNamespace(check=self.check)
        self.static=('pile','static');self.binding=None;self.generation=1;self.label_window={};self.label_key=None
    def check(self,q):
        ep=dict(recording_id='id',frames_sha256='frames',recording_sha256='recording');return q.get('source','src'),ep,[dict(tick=f*17,source_frame=f,command_roles=['object']) for f in range(q['offset'],q['offset']+51)],None
    def bind(self,trajectory,pile):
        identity=(pile,'raw','sha',self.p.scene.stamp);prior=self.binding;self.binding=identity
        return 'resident' if identity==prior else 'rebind'


def test_previous_window_exact_bound_invalidations_and_fresh_current_call():
    a,b=StubOwner(),StubOwner()
    for i,(start,reuse,audit,src,change,hits) in enumerate([(10,True,False,'A',False,0),(11,True,False,'A',False,50),(11,True,False,'A',False,51),(0,True,False,'A',False,40),(0,True,True,'A',False,0),(0,True,True,'B',False,0),(0,True,True,'B',True,0),(60,True,True,'B',False,0),(61,False,True,'B',False,0),(62,True,True,'B',False,0)]):
        req=dict(source=src,offset=start,roles=['object'],pile_sha256='pile',audit_masks=audit)
        if change:a.p.scene.stamp+=1;b.p.scene.stamp+=1
        got=a(dict(req,reuse_label_window=reuse));ref=b(req)
        assert got['labels']==ref['labels'];acc=got['accounting'];assert acc['label_window_hits']==hits and acc['label_calls']==acc['label_window_misses']==51-hits
        assert acc['rgb_frames']==1 and a.p.scene.images[-1]==start and len(a.p.scene.images)==i+1
        assert len(a.label_window)==(51 if reuse else 0)
        got['labels'][1]['command_depth_m'][0]=-999 # caller cannot mutate owned cache
        assert a.p.scene.frames[-1]==start+50 or hits>0
    with pytest.raises(ValueError): a(dict(req,reuse_label_window='false'))
