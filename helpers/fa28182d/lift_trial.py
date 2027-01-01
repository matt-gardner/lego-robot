"""One of the lesson makers, unchanged, with the play page's straight lift, for comparing both lifts on the same starts. Its recordings are for measuring, not for training.

usage: lift_trial.py MODULE ARGUMENTS OF THAT MAKER ...      with PYTHONPATH=src:scripts:experiments/planner_takeover of the checkout

STRAIGHT=1: lift straight up. UNDER=1 (elsewhere): only pieces that one to three others lie partly over, which a lift may take along. ALONG=FILE (elsewhere): how far another piece came along, a line a try.
Every run with the same seed and numbers begins from the same starts: nothing is drawn after the start.
"""
import importlib
import json
import os
import sys

module = importlib.import_module(sys.argv[1] if __name__ == '__main__' else os.environ['TRIAL_MODULE'])  # First: sets thread counts before numpy.
os.environ['TRIAL_MODULE'] = module.__name__  # Workers import this file again, which sets everything once more.

from so101 import arm_planner as planner

planner.Arm.straight_lift = os.environ.get('STRAIGHT') == '1'
usual_covered = planner.covered

if os.environ.get('UNDER') == '1':
    planner.covered = lambda scene, i: not 1 <= usual_covered(scene, i) <= 3

if os.environ.get('ALONG'):
    usual_shifts = module.shifts

    def shifts(going):
        """Also note of every try how far another piece came along in the hand: a place that fails for it only says that it failed."""
        demo = going.demo
        with open(os.environ['ALONG'], 'a') as file:
            file.write(json.dumps(dict(pieces=len(demo.scene.parts), target=int(demo.target), goal=[float(value) for value in going.trial.goal or ()], along_mm=demo.carried_along())) + '\n')
        return usual_shifts(going)
    module.shifts = shifts


if __name__ == '__main__':
    sys.argv = sys.argv[1:]
    module.main()
