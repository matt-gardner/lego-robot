"""One of the lesson makers, unchanged, with the play page's straight lift or nearly flat hand, for comparing rules on the same starts. Its recordings are for measuring, not for training.

usage: lift_trial.py MODULE ARGUMENTS OF THAT MAKER ...      with PYTHONPATH=src:scripts:experiments/planner_takeover of the checkout

STRAIGHT=1: lift straight up. PLATES=1 (elsewhere): only plates that lie flat on other pieces, whether a grasp is known or not. FLAT=1 (elsewhere): only grasps with the nearly flat hand of the play page.
UNDER=1 (elsewhere): only pieces that one to three others lie partly over, which a lift may take along.
Every run with the same seed and numbers begins from the same starts: nothing is drawn after the start.
"""
import importlib
import os
import sys

module = importlib.import_module(sys.argv[1] if __name__ == '__main__' else os.environ['TRIAL_MODULE'])  # First: sets thread counts before numpy.
os.environ['TRIAL_MODULE'] = module.__name__  # Workers import this file again, which sets everything once more.

import numpy as np

import hemmed_make
from so101 import arm_planner as planner
from so101.play.table import FLAT

planner.Arm.straight_lift = os.environ.get('STRAIGHT') == '1'
usual_order, usual_covered = planner.target_order, planner.covered


def flat_plate(cloud):
    """A plate lies flat on others: at most 6.5 mm high with its studs, at least 12 mm wide, its underside off the table."""
    level = cloud[:, :2] - cloud[:, :2].mean(0)
    narrow = float(np.ptp(level @ np.linalg.eigh(np.cov(level.T))[1][:, 0]))
    return np.ptp(cloud[:, 2]) <= .0065 and narrow >= .012 and cloud[:, 2].min() > planner.TABLE_Z + .004


if os.environ.get('PLATES') == '1':
    planner.target_order = lambda clouds, *rest: [i for i in usual_order(clouds, *rest) if flat_plate(clouds[i])]
    module.fits = lambda look: {}  # The start is taken whether today's rule has a grasp or not.

if os.environ.get('UNDER') == '1':
    planner.covered = lambda scene, i: not 1 <= usual_covered(scene, i) <= 3

if os.environ.get('FLAT') == '1':
    hemmed_make.LADDER = [dict(by=by, **FLAT) for by in (.002, .004)]


if __name__ == '__main__':
    sys.argv = sys.argv[1:]
    module.main()
