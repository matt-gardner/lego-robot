"""Synthetic parser cases; no renderer or memory measurements."""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('audit',Path(__file__).parents[1]/'scripts/audit_cold_registry.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class TestColdAudit(unittest.TestCase):
    def test_partial_has_no_savings(self):
        x=m.audit([dict(variant='metal_ad_rgb',spp=1024,pass_spp=256,frame_wh=[320,240])],124)
        self.assertFalse(x['complete']);self.assertNotIn('resident_return_shared_minus_isolated_s',x)
    def test_false_complete(self):
        with self.assertRaisesRegex(ValueError,'missing/misordered'):
            m.audit([dict(variant='metal_ad_rgb',spp=1024,pass_spp=256,frame_wh=[320,240]),dict(complete=True)],0)
