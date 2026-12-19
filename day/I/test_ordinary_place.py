"""Ordinary PLACE grade is about the brick on the table, not its incidental initial pile orientation."""
import unittest
import numpy as np
from level_contract import ordinary_grade,stable_face_options
from scipy.spatial.transform import Rotation
class Tests(unittest.TestCase):
 def grade(self,**changes):
  x=dict(xy=1.39,face=.00054,height=.005,speed=0.,preopen=True,cleared=True,withdrawn=True,rest_path=0.,rest_rot=0.,abort=None);x.update(changes);return ordinary_grade(**x)
 def test_tilted_start_flat_finish(self):
  # The old 41.38 degree lean is not an input. Sign/axis come from a stable-support preflight.
  v=np.array([[x,y,z] for x in [-.008,.008] for y in [-.004,.004] for z in [-.003,.003]]);R=Rotation.from_euler('x',41.38,degrees=True).as_matrix();f=stable_face_options(v,[0,0,0],R);self.assertEqual(f[0][1:3],(2,1));self.assertTrue(self.grade())
 def test_tipped_or_missed_goal(self):
  self.assertFalse(self.grade(face=90.003));self.assertFalse(self.grade(xy=11.476));self.assertFalse(self.grade(face=5.01))
 def test_held_or_moving_is_not_placed(self):
  for change in (dict(abort='ik'),dict(preopen=False),dict(cleared=False),dict(withdrawn=False),dict(rest_path=1.01),dict(rest_rot=1.01),dict(speed=.002),dict(height=1.1)):self.assertFalse(self.grade(**change))
if __name__=='__main__':unittest.main()
