"""Shared by where_place.py: as in where_fail.py."""
import numpy as np
from scipy.spatial.transform import Rotation

from so101.control_model import seen_command as s


def turned(pose):
    return Rotation.from_quat(np.roll(pose[3:], -1))


def seen_from_piece(link, piece, rig):
    return turned(piece).inv().apply(s.between_jaws(link, rig) - piece[:3]), turned(piece).inv() * turned(link)


def first_closing(jaw, start):
    widest = np.maximum.accumulate(jaw[start:])
    found = np.flatnonzero(jaw[start:] < widest - np.radians(5))
    return start + int(found[0]) if len(found) else None
