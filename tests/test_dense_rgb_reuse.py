"""CPU wiring only. Native state and numeric fidelity are covered by the pinned Metal receipts."""
from types import SimpleNamespace
import numpy as np
import pytest
from so101.control_model.dense_wrist_provider import DenseProvider
from so101.experimental_wrist_replay import ReplayWristScene


def test_fresh_per_frame_render_and_graph_receipts(monkeypatch):
    p=DenseProvider(graph_reuse=True,first_hit_labels=True); assert p.scene_type is ReplayWristScene
    class Scene:
        _profile={'seed':101};trace_graph=SimpleNamespace(n_recordings=0)
        def render_wrist(self,f):
            if f==8:raise ValueError('bad graph')
            self.trace_graph.n_recordings=1
            return np.full((240,320,3),f,np.uint8)
    p.scene=Scene();p.current='source';monkeypatch.setattr(p,'guard',lambda:None)
    for i in (6,7):p('source',{'tick':17*i,'source_frame':i})
    assert [(x['seed'],x['render_mode'],x['recordings_before'],x['recordings_after']) for x in p.images]==[(107,'record',0,1),(108,'reuse',1,1)]
    assert p.images[0]['sha256']!=p.images[1]['sha256'] and not any(x['fallback'] for x in p.images)
    with pytest.raises(ValueError,match='bad graph'):p('source',{'tick':136,'source_frame':8})
    assert len(p.images)==2
