"""Simulated planner commands: project the full selected geometry at the requested recorded wrist pose. No image, pose or depth cache."""
import os
from pathlib import Path
import zipfile

import cv2
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from so101.control_model.command import CommandEntity
from so101.live_dense_photo import DEFAULT_LDRAW, _Library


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


class LiveAmodal:
    def __init__(self, scene):
        root = Path(os.environ.get('SO101_LDRAW_SOURCE', DEFAULT_LDRAW))
        part = scene.parts[scene.target_index]
        with zipfile.ZipFile(root / 'complete.zip') as archive:
            triangles, _ = _Library(archive, root).part(part['part_id'], part['frame'])
        vertices = np.unique(triangles.reshape(-1, 3), axis=0)
        self.hull = vertices[ConvexHull(vertices).vertices]
        self.disk = None
        if scene.goal is not None:
            angle = np.arange(1024) * 2 * np.pi / 1024
            radius = .008 if scene.phrase == 'push' else .010
            self.disk = scene.goal + radius * np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], axis=1)

    def boxes(self, scene, i, *, allow_missing=False, signed=False):
        body = scene._bodies[i, scene.target_index]
        camera = scene._rig['camera']
        link = scene._links[i, camera['link']]
        rotation = Rotation.from_quat(np.roll(link[3:], -1)).as_matrix()
        origin = link[:3] + rotation @ camera['pos']
        basis = rotation @ camera['rot']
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
