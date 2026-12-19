import unittest
from unittest.mock import patch
import h_campaign_parity as parity

class Parity(unittest.TestCase):
    def test_decision(self):
        for place,push,expected in [(24,62,False),(75,62,True),(75,76,False),(76,76,True)]:
            with self.subTest(place=place,push=push), patch.object(parity,'snapshot',return_value={'counts':dict(view=75,grasp=56,place=place,push=push)}):
                self.assertEqual(parity.at_parity(),expected)
    def test_unavailable_never_admits(self):
        with patch.object(parity,'snapshot',side_effect=FileNotFoundError), self.assertRaises(FileNotFoundError): parity.at_parity()
