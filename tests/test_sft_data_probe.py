from types import SimpleNamespace
import pytest
from so101.control_model.sft_data_probe import SFTDataProbe, calibrate_wrapper


def records():
    timings={k:.01 for k in ('mapping_seconds','scene_render_readback_seconds',
        'tensor_preprocess_seconds','scene_update_seconds','pathtrace_seconds','readback_convert_seconds')}
    fresh=[dict(env_id=i,state_id='same-pose',frame_index=0,qpos_sha256='q',
                reused_in_batch=False,**timings) for i in range(2)]
    return fresh+[dict(fresh[0],reused_in_batch=True,**{k:0. for k in timings})]


def test_counts_coalescing_is_per_env_and_no_nested_addition():
    probe=SFTDataProbe()
    inner=probe.wrap('child',lambda:37)
    outer=probe.wrap('parent',inner)
    assert outer()==37
    report=probe.snapshot(records())
    assert report['image_requests']==3 and report['fresh_unique_images']==2
    assert report['coalesced_requests']==1
    assert report['fresh_images_by_env']=={0:1,1:1}
    assert report['stages']['parent']['calls']==report['stages']['child']['calls']==1
    assert report['stages']['parent']['inclusive_s']>=report['stages']['child']['inclusive_s']
    assert report['render_record_s']['mapping_seconds']==.02
    assert report['observer_bookkeeping_s']>=0
    assert report['GL_label_calls']==report['GL_segmentation_calls']==0
    with pytest.raises(AssertionError,match='identities'):
        probe.snapshot(records()[:1]*2)


def test_scoped_patches_preserve_result_and_restore_on_exception():
    result=object()
    class Renderer:
        def _update_scene(self,*args): return None
        def _pixels(self,*args): return result
        def render(self,*args):
            self._update_scene()
            return self._pixels()
    renderer=Renderer()
    parent=SimpleNamespace(tensor_hash=lambda x:x,verify_consumed_images=lambda x:x,
                           default_collate=lambda x:x)
    sim=SimpleNamespace(_recording_command_labels=lambda:result,_segmentation_image=lambda:result)
    original=renderer.render
    active=[True]
    probe=SFTDataProbe(active=lambda:active[0])
    with pytest.raises(RuntimeError,match='sentinel'):
        with probe.capture(parent,renderer,[sim]):
            assert renderer.render() is result
            assert sim._recording_command_labels() is result
            assert sim._segmentation_image() is result
            active[0]=False
            assert renderer.render() is result  # no new events when inactive
            raise RuntimeError('sentinel')
    assert renderer.render==original
    assert renderer.render() is result
    report=probe.snapshot(records())
    assert report['stages']['Metal_render_total']['calls']==1
    assert report['stages']['Metal_scene_update_host']['calls']==1
    assert report['GL_label_calls']==report['GL_segmentation_calls']==1
    assert probe.stack==[]


def test_wrapper_calibration_is_bounded_and_not_speedup_claim():
    report=calibrate_wrapper(5)
    assert report['samples']==5
    assert report['wrapped_s']>=0 and report['unwrapped_s']>=0
    assert 'not causal' in report['scope']
