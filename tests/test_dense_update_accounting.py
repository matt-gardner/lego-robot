from types import SimpleNamespace
import numpy as np
import pytest
from so101.control_model.dense_wrist_provider import DenseProvider


def test_update_totals_span_samples_exclude_validation_and_distinguish_rebuild(monkeypatch,tmp_path):
    p=DenseProvider(graph_reuse=True);monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK','0');monkeypatch.setattr(p,'guard',lambda:None)
    from so101.control_model.dense_tape import sha
    for folder in ('a','b'):
        raw=tmp_path/folder;raw.mkdir();(raw/'episode.npz').write_bytes(folder.encode())
    class Scene:
        phrase='view';target_index=1;_profile={'samples':1024,'seed':100}
        @classmethod
        def open(cls,*_,**__):
            s=cls();s.trace_graph=SimpleNamespace(n_recordings=0);return s
        def render_wrist(self,f):
            self.trace_graph.n_recordings=min(2,self.trace_graph.n_recordings+1);return np.zeros((240,320,3),np.uint8)
    p.scene_type=Scene;monkeypatch.setattr('so101.control_model.dense_wrist_provider.mi.variant',lambda:'metal_ad_rgb');monkeypatch.setattr(p,'close',lambda:None)
    rows=[dict(command_boxes=[],source_frame=i,tick=i) for i in range(3)]
    def sample(folder):
        raw=tmp_path/folder;md=dict(recording_id=folder,recording_sha256=sha(raw/'episode.npz'),dense_recording=str(raw),task='view',target=1)
        p.prepare(raw,md,rows,0,2)
        for r in rows:p(raw,r)
    p.begin_update();sample('a');sample('b');r=p.finish_update(2)
    assert (r['scene_loads'],r['scene_switches'],r['graph_recordings'],r['graph_rerecordings'],r['warm_reuse_frames'],r['rgb_frames'])==(2,1,4,2,2,6)
    sample('a')  # held-out materialization outside optimizer update
    p.begin_update();sample('a');r=p.finish_update(1); assert r['warm_reuse_frames']==3 and r['scene_loads']==0
    p.begin_update()
    with pytest.raises(ValueError,match='incomplete'):p.finish_update(1)
