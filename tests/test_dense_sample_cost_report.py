"""Synthetic telemetry schema tests, not training/performance fixtures."""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('report',Path(__file__).parents[1]/'scripts/report_dense_sample_cost.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def row():
    im=dict(tick=100,source_frame=12,seed=1120,fallback=False,render_mode='reuse',recordings_before=2,recordings_after=2,render_seconds=2.)
    s=dict(row='test',tick=100,images=[im],first_target_frame=13,last_target_frame=62,label_calls=51,cached_label_frames=0,scene_changed=False,scene_switched=False,scene_load_seconds=0.,label_seconds=1.)
    a=dict(samples=1,rgb_frames=1,recording_ids=['test'],scene_loads=0,stock_frames=0,warm_reuse_frames=1,scene_load_seconds=0.,label_seconds=1.,label_calls=51,rgb_seconds=2.,fallback_frames=0)
    return dict(step=1,batch_size=1,last_live_sample=s,render_accounting=a,data_seconds=4.)


class SampleReport(unittest.TestCase):
    def test_exact_recorded_interval(self):
        x=m.report({'steps':[row()]},1,1);self.assertEqual(x['median_full_sample_s'],4.);self.assertEqual(x['samples'][0]['unattributed_remainder_s'],1.)
    def test_four_images_rejected(self):
        r=row();r['last_live_sample']['images']*=4
        with self.assertRaisesRegex(ValueError,'not a one-current-image'):m.report({'steps':[r]},1,1)
    def test_batched_rejected(self):
        r=row();r['batch_size']=2
        with self.assertRaisesRegex(ValueError,'not an individual sample'):m.report({'steps':[r]},1,1)
    def test_wrong_tick_rejected(self):
        r=row();r['last_live_sample']['images'][0]['tick']-=1
        with self.assertRaisesRegex(ValueError,'not the current observation'):m.report({'steps':[r]},1,1)
