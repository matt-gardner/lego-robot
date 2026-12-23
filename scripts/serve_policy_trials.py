"""Physics side of a policy trial: runs where the pinned engine is, and waits for joint targets from run_policy_trials.py.

usage: serve_policy_trials.py DATA EXCHANGE [--idle-limit SECONDS] [--time-limit SECONDS]

DATA is only read. EXCHANGE is an empty folder both sides can see. Each trial starts from a recording's
first state and is measured by the recorder's own checks. A start message with ``late``, such as
``dict(phase='close', offset_s=-.2)``, lets the recording run up to there before the policy takes over; see PolicyTrial.
A process keeps the engine build and settings of its
first recording and refuses those made with others; serve them from a second process and folder. It ends when
the other side says so, or after the idle limit.
"""
import argparse
import os
from pathlib import Path
import sys
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')  # Must precede numpy.

import numpy as np

from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.exchange import receive, send
from so101.policy_trial import PolicyTrial
from so101.trajectory_data import load_trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('exchange', type=Path)
    parser.add_argument('--idle-limit', type=float, default=1800.)
    parser.add_argument('--time-limit', type=float, default=float('inf'), help='physics seconds before a trial is given up, reported as an error')
    args = parser.parse_args()
    demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = args.time_limit
    arm = None
    send(args.exchange, 'ready')
    while True:
        info, _ = receive(args.exchange, 'start', timeout=args.idle_limit)
        if info.get('finish'):
            return
        started, trial = time.time(), None
        try:
            trajectory = load_trajectory(args.data / 'trajectories' / info['trajectory'])
            demo_recorder.engine(trajectory.doc['engine'], args.data / 'engine')
            arm = arm or planner.Arm(str(args.data / 'robot' / f"robot-{trajectory.doc['robot_sha256']}.json"))
            trial = PolicyTrial(arm, trajectory, info.get('limit_s'), info.get('late'))
            step, going = 0, True
            while going:
                send(args.exchange, f'seen-{step}', **trial.observe())
                reply, arrays = receive(args.exchange, f'targets-{step}', timeout=args.idle_limit)
                if reply.get('abandon'):
                    trial.failure = 'abandoned: ' + reply['abandon']
                    break
                going, step = trial.run(arrays['targets']), step + 1
            result = dict(trial.outcome(), wall_s=time.time() - started)
        except Exception as error:  # Reported as an error, never as a policy failure.
            result = dict(error=f'{type(error).__name__}: {error}')
        # Observations and targets as recorded, for looking at afterwards. This is not a training recording.
        channels = {} if trial is None else trial.demo.recorder.channels()
        send(args.exchange, 'result', result, **{key: np.asarray(value) for key, value in channels.items()})


if __name__ == '__main__':
    sys.exit(main())
