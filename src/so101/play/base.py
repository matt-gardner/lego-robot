"""Where the robot stands on the table. All of the robot's numbers are told from its own foot, so when it moves they change for everything else."""
import numpy as np

HERE = (0., 0., 0.)  # Where every recording has it: x, y in metres and the direction it faces, in radians.


def seen_from(base, poses, back=False):
    """Poses [N, 7] (x, y, z, quaternion with w first) as told from a robot at ``base``; with ``back`` from there to ``HERE``."""
    poses = np.asarray(poses, float)
    x, y, angle = (float(value) for value in base)
    if not back:
        c, s = np.cos(angle), np.sin(angle)
        x, y, angle = -c * x - s * y, s * x - c * y, -angle
    c, s, w, z = np.cos(angle), np.sin(angle), np.cos(angle / 2), np.sin(angle / 2)
    a, b, d, e = poses[:, 3:].T
    return np.c_[c * poses[:, 0] - s * poses[:, 1] + x, s * poses[:, 0] + c * poses[:, 1] + y, poses[:, 2], w * a - z * e, w * b - z * d, w * d + z * b, w * e + z * a]


def walls_from(base, walls):
    """Walls (middle, half size, turn) as told from a robot at ``base``."""
    moved = seen_from(base, np.reshape([[*middle, *turn] for middle, _, turn in walls], (-1, 7)))
    return [(pose[:3].tolist(), half, pose[3:].tolist()) for pose, (_, half, _) in zip(moved, walls)]


def spot_from(base, before, spot):
    """The same spot (x, y) on the table for a robot that stood at ``before`` and now stands at ``base``."""
    return seen_from(base, seen_from(before, [[*spot, 0., 1., 0., 0., 0.]], back=True))[0, :2].tolist()
