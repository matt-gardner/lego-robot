"""Partial or rejected runs must not produce performance claims."""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('audit',Path(__file__).parents[1]/'scripts/audit_wrist_graph_metal.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


class TestPartial(unittest.TestCase):
    def test_partial(self):
        rows=[dict(variant='metal_ad_rgb',spp=1024,pass_spp=256),dict(stage='starting_probes',arm='B')]
        res=audit.audit(rows);self.assertFalse(res['complete']);self.assertNotIn('timed_arms',res)

    def test_malformed_completed(self):
        rows=[dict(variant='metal_ad_rgb',spp=1024,pass_spp=256),dict(complete=True)]
        with self.assertRaisesRegex(ValueError,'incomplete state schedule'):audit.audit(rows)
