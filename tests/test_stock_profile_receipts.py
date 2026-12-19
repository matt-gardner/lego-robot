"""Synthetic parser fixtures only: no renderer invocation or performance claims."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('summary',Path(__file__).parents[1]/'scripts/summarize_stock_profile.py')
summary=importlib.util.module_from_spec(spec);spec.loader.exec_module(summary)


def fixture(path,mode):
    rows=[dict(source='test',episode_sha='row',rig_sha='rig',profile_sha='profile',variant='metal_ad_rgb',image_wh=[320,240],spp=1024,pass_spp=256,mode=mode)]
    for i in range(3):
        timer=dict(wall_s=1.,main_thread_cpu_s=.7,process_cpu_s=.8)
        phases={k:timer for k in ('mi_render_inclusive','post_return_eval','post_return_flush','post_return_sync','pose_update')}
        kernels=[] if mode=='plain' else [dict(type='JIT',hash='abc',device_buffer_ms=250.,codegen_ms=1.,compile_ms=0.,cache_hit=True,ir_contains_intersection=True)]
        rows.append(dict(frame=i,ordinal=i,seed=i+1108,pose_sha=['p',str(i)],advance=1,phases=phases,rgb_call=dict(wall_s=5.),kernels=kernels))
    rows.append(dict(complete=True));path.write_text('\n'.join(map(json.dumps,rows)))


class TestStockProfile(unittest.TestCase):
    def test_compare(self):
        with tempfile.TemporaryDirectory() as td:
            a,b=Path(td)/'a',Path(td)/'b'; fixture(a,'plain');fixture(b,'history')
            x=summary.audit([a,b]);self.assertEqual(x['history_minus_plain_mi_render_s'],[0.,0.,0.]);self.assertEqual(x['warm_median']['history']['device_buffer_span_sum_s'],.25)
    def test_unmatched(self):
        with tempfile.TemporaryDirectory() as td:
            a,b=Path(td)/'a',Path(td)/'b';fixture(a,'plain');fixture(b,'history');b.write_text(b.read_text().replace('"rig"','"other"'))
            with self.assertRaisesRegex(ValueError,'mismatched'):
                summary.audit([a,b])
