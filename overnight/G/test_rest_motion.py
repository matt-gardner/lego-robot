"""CPU-only regression for the command motion analyzer, independent of any outcome verdict."""
import json,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
script=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick/s1750_motion.py'
class Rest(unittest.TestCase):
 def test_held_prefix_rest_does_not_consume_transport(self):
  phases=['settle','hold','rest','rest','transport','place','release','retract','rest','rest','rest'];times=np.arange(len(phases))*.25;b=np.zeros((len(times),2,7));b[:,:,3]=1;l=np.zeros((len(times),6,7));l[:,:,3]=1;b[:,0,0]=[0,0,0,0,.03,.075,.075,.075,.075,.0751,.075];r=dict(command='place',part='fixture');
  with tempfile.TemporaryDirectory() as td:
   f=Path(td)/'test.npz';np.savez(f,bodies=b,links=l,phase=phases,t=times,target=0,result=json.dumps(r));subprocess.run([sys.executable,str(script),str(f)],check=True);m=json.loads(f.with_suffix('.motion.json').read_text());self.assertAlmostEqual(m['phase']['rest']['world_path_mm'],.2);self.assertAlmostEqual(m['historical_pooled_rest']['world_path_mm'],75.2);self.assertEqual(m['rest_measurement_scope']['earlier_rest_frames'],2);self.assertEqual(m['phase']['rest']['first_s'],2.0);self.assertEqual(m['phase']['rest']['last_s'],2.5)
if __name__=='__main__':unittest.main()
