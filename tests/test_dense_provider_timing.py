import numpy as np
import so101.control_model.dense_wrist_provider as wrist


def test_warm_sample_counts_real_calls_and_skips_cached_labels(tmp_path, monkeypatch):
    monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK','0')
    provider = wrist.DenseProvider()
    monkeypatch.setattr(provider, 'guard', lambda: None)
    class Scene:
        _profile = {'seed':1108}
        def wrist_label_window(self, frames):
            return [dict(command_roles=['object'],command_visibility=[0], command_depth_m=[0]) for _ in frames]
        def render_wrist(self, f): return np.zeros((240,320,3), np.uint8)
    provider.key='record'; provider.scene=Scene()
    episode=dict(recording_sha256='record',dense_recording=str(tmp_path),recording_id='id')
    rows=[dict(source_frame=i,tick=i,command_roles=['object']) for i in range(3)]
    provider.prepare(tmp_path,episode,rows,0,2)
    assert (provider.last['label_calls'],provider.last['cached_label_frames'])==(3,0)
    provider(tmp_path,rows[0]); assert len(provider.last['images'])==1
    assert provider.last['images'][0]['render_seconds']>=0
    provider.prepare(tmp_path,episode,rows,0,np.int64(2))
    import json
    json.dumps(provider.last,allow_nan=False)
    assert (provider.last['label_calls'],provider.last['cached_label_frames'])==(0,3)
    assert provider.last['label_seconds']>=0 and provider.last['scene_load_seconds']==0
    assert not provider.last['images']
