"""For the audits: recordings whose jaws begin to close while the hand is still arriving (flowing.py), with the phase "close" begun where the hand has arrived.

The audits measure where the hand is when the phase "close" begins. Without a wait that is ``flowing.AHEAD`` before the hand is there. Such a recording is known by the arm's orders: they are still under way as that phase begins, while in all others they
rest by then. The phase then counts from ``AHEAD`` + ``TAKES_OUT`` later on, when the jaws do not touch the piece yet. The limits stay as they are.
"""
import functools

import numpy as np

from so101.demo_recorder import DT

AHEAD, TAKES_OUT, LOOK, MOVES = .12, .28, 5, 4e-4  # Seconds: until the hand is there, and until its last error is taken out (``LEAD_AFTER`` + ``LEAD_S``), as grasps with a wait have done before they close; ticks, and radians that some arm joint's order must change in them.


def arrived(phases, told):
    """The phases with "close" begun where the hand has arrived."""
    phases = np.array(phases)
    for close in np.flatnonzero((phases[1:] == 'close') & (phases[:-1] != 'close')) + 1:
        if close + LOOK < len(told) and np.abs(told[close + LOOK, :5] - told[close, :5]).max() > MOVES:
            phases[close:min(len(phases), close + round((AHEAD + TAKES_OUT) / DT))] = phases[close - 1]
    return phases


def with_arrival(load):
    @functools.wraps(load)
    def loaded(*args, **more):
        recording = load(*args, **more)
        recording._decoded['tick_phase'] = arrived(recording['tick_phase'], recording['requested_joint_targets_rad'])
        return recording
    return loaded
