"""For the audits: recordings whose jaws begin to close while the hand is still arriving (flowing.py), with the phase "close" begun where the hand has arrived.

The audits measure where the hand is when the phase "close" begins. Without a wait that is ``flowing.AHEAD`` before the hand is there. Such a recording is known by the arm's orders: they are still under way as that phase begins, while in all others they
rest by then. The phase then counts from ``flowing.AHEAD`` and ``CATCHES_UP`` later on; a hand trails its order by about that. The limits stay as they are.
"""
import functools

import numpy as np

from so101.demo_recorder import DT

AHEAD, CATCHES_UP, LOOK, MOVES = .12, .10, 5, 4e-4  # Seconds as in flowing.py; ticks, and radians that some arm joint's order must change in them.


def with_arrival(load):
    @functools.wraps(load)
    def loaded(*args, **more):
        recording = load(*args, **more)
        phases, told = np.array(recording['tick_phase']), recording['requested_joint_targets_rad']
        begins = np.flatnonzero((phases[1:] == 'close') & (phases[:-1] != 'close')) + 1
        for close in begins:
            if close + LOOK < len(told) and np.abs(told[close + LOOK, :5] - told[close, :5]).max() > MOVES:
                phases[close:min(len(phases), close + round((AHEAD + CATCHES_UP) / DT))] = phases[close - 1]
        recording._decoded['tick_phase'] = phases
        return recording
    return loaded
