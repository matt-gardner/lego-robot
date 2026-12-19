"""Partial or rejected runs must not produce performance claims."""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('audit',Path(__file__).parents[1]/'scripts/audit_wrist_graph_metal.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


class TestPartial(unittest.TestCase):
    def test_sparse_repeat_envelope_not_byte_identity(self):
        def metric(n,m=1):return dict(different_channels=n,max_code=m)
        self.assertTrue(audit.within_stock_repeat(dict(stock_repeat=metric(0,0),candidate=metric(8))))
        self.assertFalse(audit.within_stock_repeat(dict(stock_repeat=metric(0,0),candidate=metric(9))))
        self.assertFalse(audit.within_stock_repeat(dict(stock_repeat=metric(3),candidate=metric(1,2))))

    def test_rerecord_is_not_warm_replay(self):
        self.assertIn('not established',audit.adjacent_status(0,0))
        self.assertEqual(audit.adjacent_status(1,2),'re-recording')
        self.assertIn('reuse',audit.adjacent_status(2,2))

    def test_partial(self):
        rows=[dict(variant='metal_ad_rgb',spp=1024,pass_spp=256),dict(stage='starting_probes',arm='B')]
        res=audit.audit(rows);self.assertFalse(res['complete']);self.assertNotIn('timed_arms',res)

    def test_malformed_completed(self):
        rows=[dict(variant='metal_ad_rgb',spp=1024,pass_spp=256),dict(complete=True)]
        with self.assertRaisesRegex(ValueError,'incomplete state schedule'):audit.audit(rows)
