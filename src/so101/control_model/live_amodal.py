"""Simulated planner commands: project the full selected geometry at the requested recorded wrist pose. No image, pose or depth cache."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from so101.control_model.command import WRIST_CAMERA_FOV_Y_DEGREES, CommandEntity


class UnrepresentableProjection(ValueError):
    """Finite geometry that cannot be expressed as a full wrist-frame box."""


def project(points, origin, basis, focal, role, *, signed=False):
    xyz = np.einsum('ij,jk->ik', points - origin, basis, optimize=False)
    depth = -xyz[:, 2]
    if not np.isfinite(xyz).all():
        raise ValueError('Nonfinite recorded geometry')
    if not (np.min(depth) > .001 or (signed and np.max(depth) < -.001)):
        raise UnrepresentableProjection('Singular/crossing projection or unsupported negative depth')
    uv = xyz[:, :2] / depth[:, None] * [focal, -focal] + [160., 120.]
    (cx, cy), (w, h), angle = cv2.minAreaRect(uv.astype('float32'))
    theta = np.deg2rad(angle)
    if w < h:
        w, h = h, w
        theta += np.pi / 2
    if not (-4 <= cx / 320 <= 5 and -4 <= cy / 240 <= 5 and 0 < h <= w <= 400):
        raise UnrepresentableProjection('Full box outside representable command range')
    box = (cx / 320, cy / 240, w / 400, h / 400, float((theta + np.pi / 2) % np.pi - np.pi / 2))
    return CommandEntity(role, role, box).box_features


ACROSS = np.arange(64) * np.pi / 64  # Directions in which the width is measured.
SIGHT_SCALE = 120 / np.tan(np.deg2rad(WRIST_CAMERA_FOV_Y_DEGREES) / 2) / 400  # One radian straight ahead, in the size unit of ``project``.
SIGHT_SIZE = 9


def sight(points, centre, origin, basis):
    """Where something is and how large it looks from the camera, for any position around it.

    Returns nine numbers in the camera's optical frame (x right, y down, z forward). x, y and z are the unit
    direction to ``centre``; z is negative behind the camera. The rest is a symmetric 3x3 tensor S of the
    apparent size: along a direction across the line of sight it gives the width there, as a chord on the unit
    sphere around the camera, so it stays below 2 radians however close the piece is. In order:
    x, y, trace(S)/2, (Sxx-Syy)/2, Sxy, z, Szz, Sxz, Syz. Straight ahead the first five are, up to scale and
    shift, the centre and size that ``project`` gives, and the last three vanish.

    Nothing jumps: not at the image border, where the piece crosses the lens plane, or directly behind.
    Only a centre exactly at the camera has no direction.
    """
    frame = np.asarray(basis, float) * [1., -1., -1.]
    away = np.asarray(centre, float) - origin
    distance = float(np.linalg.norm(away))
    points = np.asarray(points, float) - centre
    if not (np.isfinite(points).all() and np.isfinite(distance) and distance > 1e-6):
        raise ValueError('Nonfinite geometry, or its centre is at the camera')
    with np.errstate(all='ignore'):  # Accelerate reports stray floating point flags for finite products.
        toward = away @ frame / distance
        first = np.cross(toward, np.eye(3)[np.argmin(np.abs(toward))])
        first /= np.linalg.norm(first)
        plane = np.stack([first, np.cross(toward, first)])
        across = np.stack([np.cos(ACROSS), np.sin(ACROSS)], 1) @ plane
        width = np.ptp(points @ frame @ across.T, axis=0)
        width = width / np.sqrt(distance ** 2 + width ** 2 / 4)
        # A rectangle's width over all directions gives back its sides exactly; any other outline varies smoothly.
        mean, even, odd = np.pi / 4 * width.mean(), *(3 * np.pi / 4 * (width * wave(2 * ACROSS)).mean() for wave in (np.cos, np.sin))
        size = SIGHT_SCALE * plane.T @ np.array([[mean + even, odd], [odd, mean - even]]) @ plane
    return (toward[0], toward[1], np.trace(size) / 2, (size[0, 0] - size[1, 1]) / 2, size[0, 1], toward[2], size[2, 2], size[0, 2], size[1, 2])


class LiveAmodal:
    def __init__(self, scene):
        self.hull = scene.library.hull(scene.parts[scene.target_index])
        self.middle = (self.hull.min(0) + self.hull.max(0)) / 2
        self.disk = self.goal = None
        if scene.goal is not None:
            angle = np.arange(1024) * 2 * np.pi / 1024
            radius = .008 if scene.phrase == 'push' else .010
            self.goal = scene.goal
            self.disk = scene.goal + radius * np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], axis=1)

    @staticmethod
    def camera(scene, i):
        camera = scene._rig['camera']
        link = scene._links[i, camera['link']]
        rotation = Rotation.from_quat(np.roll(link[3:], -1)).as_matrix()
        return link[:3] + rotation @ camera['pos'], rotation @ camera['rot']

    def sights(self, scene, i):
        """``sight`` of the piece and, where the command has one, the goal. Always known."""
        body, (origin, basis) = scene._bodies[i, scene.target_index], self.camera(scene, i)
        turn = Rotation.from_quat(np.roll(body[3:], -1)).as_matrix()
        found = [sight(self.hull @ turn.T + body[:3], turn @ self.middle + body[:3], origin, basis)]
        return found if self.disk is None else [*found, sight(self.disk, self.goal, origin, basis)]

    def boxes(self, scene, i, *, allow_missing=False, signed=False):
        body = scene._bodies[i, scene.target_index]
        origin, basis = self.camera(scene, i)
        focal = 120 / np.tan(np.deg2rad(scene._rig['wrist_fovy']) / 2)
        world = self.hull @ Rotation.from_quat(np.roll(body[3:], -1)).as_matrix().T + body[:3]
        boxes = []
        for role, points in [('object', world), ('destination', self.disk)]:
            if points is None:
                continue
            try:
                boxes.append(project(points, origin, basis, focal, role, signed=signed))
            except UnrepresentableProjection:
                if not allow_missing:
                    raise
                boxes.append(None)
        return boxes
