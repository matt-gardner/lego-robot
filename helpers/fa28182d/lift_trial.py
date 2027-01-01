"""One of the lesson makers, unchanged, with the play page's straight lift, for comparing both lifts on the same starts. Its recordings are for measuring, not for training.

usage: lift_trial.py MODULE ARGUMENTS OF THAT MAKER ...      with PYTHONPATH=src:scripts:experiments/planner_takeover of the checkout

STRAIGHT=1: lift straight up. UNDER=1 (elsewhere): only pieces that one to three others lie partly over, which a lift may take along.
Every run with the same seed and numbers begins from the same starts: nothing is drawn after the start.
"""
import importlib
import os
import sys

module = importlib.import_module(sys.argv[1] if __name__ == '__main__' else os.environ['TRIAL_MODULE'])  # First: sets thread counts before numpy.
os.environ['TRIAL_MODULE'] = module.__name__  # Workers import this file again, which sets everything once more.

from so101 import arm_planner as planner

planner.Arm.straight_lift = os.environ.get('STRAIGHT') == '1'
usual_covered = planner.covered

if os.environ.get('UNDER') == '1':
    planner.covered = lambda scene, i: not 1 <= usual_covered(scene, i) <= 3


if __name__ == '__main__':
    sys.argv = sys.argv[1:]
    module.main()
