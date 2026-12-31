"""The rule for the two twins of a grasp, half a turn apart (Matt's observation, coordinator, 31 Dec 20:15Z): always the one with the smaller turn of the wrist from the present hand; the other only where the short one is impossible; near 90 degrees, where both are as far, the state is left out.

``twin_of`` reads a finished answer. It is kept in the recording as ``correction.twin_side``: {turn_deg, twin_turn_deg, side: "short" | "long" | "stays", twin_blocked: null | "joint limit" | "does not fit"}. Turn: of the wrist roll joint, from the decision to the grasp.
"Does not fit": the twin is not among ``correction.right_grasps``, which has every grasp that the planner's fingers and arm fit at the piece from there.
"""
import json
from pathlib import Path

import numpy as np

from so101 import grasp_continuation as grasping

EVEN, SAME_PLACE, HALF_TURN = 10., .020, 150.  # Degrees from 90 within which nothing is taught if both are possible; metres and degrees by which a right grasp counts as the twin.


def twin_of(arm, folder):
    """``(facts, why not to teach it or None)``"""
    entry = json.loads((Path(folder) / 'trajectory.json').read_text())['correction']
    last = entry['tries'][-1]
    if not last.get('grasp_joints'):  # Closes where it stands.
        return dict(turn_deg=0., twin_turn_deg=180., side='stays', twin_blocked=None), None
    with np.load(Path(folder) / 'motion.npz') as file:
        start = float(np.degrees(file['tick_joint_positions_rad'][entry['decision_tick'], 4]))
    low, high = np.degrees(np.asarray(arm.world.arm_limits(), float)[4])
    end = float(np.degrees(last['grasp_joints'][4]))
    others = sorted((end - 180., end + 180.), key=lambda roll: abs(roll - start))
    inside = [roll for roll in others if low < roll < high]
    turn, twin = end - start, (inside or others)[0] - start
    site, quat = np.asarray(last['grasp'][:3], float), np.asarray(last['grasp'][3:7], float)
    fits = any(np.linalg.norm(np.asarray(row[:3]) - site) < SAME_PLACE and np.degrees(grasping.turn_between(np.asarray(row[3:7], float), quat)) > HALF_TURN for row in entry.get('right_grasps') or ())
    blocked = 'joint limit' if not inside or abs(twin) > 180 else None if fits else 'does not fit'  # Over 180: only the long way round is within the limits.
    facts = dict(turn_deg=round(turn, 1), twin_turn_deg=round(twin, 1), side='short' if abs(turn) <= abs(twin) else 'long', twin_blocked=blocked)
    why = None
    if blocked is None:
        why = 'both twins as far' if abs(abs(turn) - 90) <= EVEN else 'not the short side' if facts['side'] == 'long' else None
    return facts, why


def keep(folder, facts):
    path = Path(folder) / 'trajectory.json'
    doc = json.loads(path.read_text())
    doc['correction']['twin_side'] = facts
    partial = path.with_suffix('.partial')
    partial.write_text(json.dumps(doc))
    partial.rename(path)
