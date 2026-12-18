"""Exercise queue admission markers without touching an attempt or stopping a worker."""
from pathlib import Path
import tempfile,unittest,json
from cutoff import mark_pending
from collect import root
class Cutoff(unittest.TestCase):
 def test_no_flags_and_preserve_started(self):
  with tempfile.TemporaryDirectory(dir=root) as td:
   d=Path(td);mark_pending(d,'check');r=json.loads((d/'check.json').read_text());self.assertEqual(r['stage_status'],'pending_at_cutoff');self.assertNotIn('replay_energy_checked',r);mark_pending(d,'check');self.assertEqual(r,json.loads((d/'check.json').read_text()));(d/'images.log').touch();mark_pending(d,'images');self.assertFalse((d/'images.json').exists())
if __name__=='__main__':unittest.main()
