"""Jaw-opening direction from link poses (no SO-101 frame assumptions): a point at the grasp site, carried by the moving
jaw, moves along the opening direction when the gripper opens. The fixed finger leaves a released part by moving the
opposite way. Arm links 4 (gripper/fixed jaw) and 5 (moving jaw) as returned by World.arm_poses (xyz + wxyz)."""
import numpy as np


def _rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def fixed_finger_away(links_closed, links_open, site_xyz):
    """World unit vector (xy, z=0) moving the fixed finger away from the part between the jaws."""
    p4c, R4c = np.asarray(links_closed[4][:3]), _rot(links_closed[4][3:])
    p4o, R4o = np.asarray(links_open[4][:3]), _rot(links_open[4][3:])
    p5c, R5c = np.asarray(links_closed[5][:3]), _rot(links_closed[5][3:])
    p5o, R5o = np.asarray(links_open[5][:3]), _rot(links_open[5][3:])
    s = np.asarray(site_xyz, float)
    loc5 = R5c.T @ (s - p5c)                     # site point carried by the moving jaw
    moved = p5o + R5o @ loc5
    # remove the arm's own motion between the two samples (express both in the gripper frame)
    d_g = R4o.T @ (moved - p4o) - R4c.T @ (s - p4c)
    d = R4o @ d_g
    d = -d[:2]
    n = np.linalg.norm(d)
    return None if n < 1e-9 else np.r_[d / n, 0.]
