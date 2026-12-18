"""Prospective validation exclusion cannot silently leak through the old photo-prep index."""
import unittest
from grounded_index import eligible
class TestValidationExclusion(unittest.TestCase):
 def test_no_prospective_or_same_family_row(self):
  baseline={'old','oldretry'};excluded={'list26:seed_01875'}
  row=lambda id,seed,ok=True:{'id':id,'canonical_pile_group':f'list26:seed_{seed:05d}','grounded_behavior_success':ok}
  self.assertTrue(eligible(row('old',1871),baseline,excluded))
  self.assertFalse(eligible(row('oldretry',1875),baseline,excluded))
  self.assertFalse(eligible(row('new',1875),baseline,excluded))
  self.assertFalse(eligible(row('new',1876),baseline,excluded))
  self.assertFalse(eligible(row('old',1871,False),baseline,excluded))
if __name__=='__main__':unittest.main()
