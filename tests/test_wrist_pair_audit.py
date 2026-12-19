"""Synthetic audit fixtures; not measurements."""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('pair',Path(__file__).parents[1]/'scripts/audit_wrist_pair.py');pair=importlib.util.module_from_spec(spec);spec.loader.exec_module(pair)


def rows():
    z=dict(max_code=0,different_channels=0,mae=0.);c=dict(max_code=1,different_channels=3,mae=.00001)
    rr=[dict(variant='metal_ad_rgb',spp=1024,pass_spp=256,frame_wh=[320,240],case='wrist',source='fixture')]
    for a in ('B','A0','A1'):
        rr.append(dict(stage='build',arm=a,wall_s=1.))
        for i,(f,seed) in enumerate([(63,1171),(64,1171),(64,1172),(65,1173),(66,1174)]):
            rr.append(dict(stage='frame',arm=a,ordinal=i,frame=f,seed=seed,pose_sha=['x',str(f)],target_sha='t',jaw_sha=None,wall_s=float(i+1),recording_before=int(i>0),recording_after=1))
            if a=='A1':rr.append(dict(stage='matched',ordinal=i,passed=True,candidate=c,stock_repeat=z))
    for kind in ('pose','seed'):rr.append(dict(stage='counterfactual',kind=kind,passed=True,roi_pixels=20,stock_contrast=dict(max_code=6,different_channels=20),correct=z,wrong=dict(mae=1.)))
    return rr+[dict(stage='complete',state_valid=True,warm_reuse=True)]


class TestPair(unittest.TestCase):
    def test_matched_moving_only(self):
        result=pair.audit(rows(),0); self.assertEqual(result['warm_moving_frames'],[65,66]); self.assertEqual(result['warm_median']['B'],4.5)
    def test_timeout_has_no_speed(self):
        self.assertNotIn('warm_median',pair.audit(rows()[:-1],124))
    def test_no_rerecord_as_warm(self):
        r=rows();next(v for v in r if v.get('arm')=='B' and v.get('ordinal')==4)['recording_after']=2
        with self.assertRaisesRegex(ValueError,'unproven warm replay'):pair.audit(r,0)
    def test_timing_not_accepted_under_loss(self):
        r=rows();next(v for v in r if v.get('stage')=='matched')['candidate']=dict(max_code=2,different_channels=1)
        with self.assertRaisesRegex(ValueError,'RGB outside'):pair.audit(r,0)
