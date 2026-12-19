"""Parser tests use synthetic timing placeholders only; no renderer invocation."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('summary',Path(__file__).parents[1]/'scripts/summarize_wrist_metal.py')
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def fixture():
    rows = [dict(variant='metal_ad_rgb',mitsuba='3.9.1',samples=1024,pass_spp=256,image_wh=[320,240],
                 mode='online',order='AAB',git_sha='fixture',episode_sha='fixture')]
    for rep,(arm,t) in enumerate(zip('AAB',[10.,12.,10.4])):
        fields = dict(rep=rep,arm=arm)
        rows.append(dict(**fields,build_s=0.))
        rows.append(dict(**fields,kind='rgb',frame=50,pose=['a','b'],sha='x',advance=1,frame_e2e_s=t,
                         update_s=0.,trace_film_s=t,readback_conversion_remainder_s=0.,different_channels=0,max_code=0,mae=0.))
        rows.append(dict(**fields,mesh_exact=True,instrumented_window_wall_s=t,window_including_build_s=t,
                         memory=dict(process_peak_rss_bytes=0)))
    return rows+[dict(comparison_complete=True,all_exact=True)]


class TestReceipt(unittest.TestCase):
    def test_inconclusive(self):
        self.assertIn('inconclusive',summary.summarize(fixture())['matched_rgb_contrasts'][0]['comparison'])

    def test_occlusion_requires_surviving_and_blocked_pixels(self):
        r = dict(frame=444,projected_disk=[['disk',1448]],masks=[['obj',72],['goal',1361]],blocked_disk_pixels=87,
                 labels=dict(command_roles=['object','destination'],command_visibility=[1.,1.]))
        self.assertEqual(summary.disk_witness(r)['visible_pixels'],1361)
        r['blocked_disk_pixels'] = 1
        with self.assertRaisesRegex(ValueError,'inconsistent destination occlusion counts'):
            summary.disk_witness(r)

    def test_partial(self):
        with self.assertRaisesRegex(ValueError,'incomplete receipt'):
            summary.summarize(fixture()[:-1])

    def test_wrong_pose(self):
        rows = fixture()
        rows[-3]['pose'] = ['different','pose']
        with self.assertRaisesRegex(ValueError,'identical moving poses'):
            summary.summarize(rows)
