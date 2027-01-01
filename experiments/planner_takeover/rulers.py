"""The ruler on a LEGO piece: how much of its studs and tubes the wrist camera sees. Studs stand 8 mm apart and are 4.8 mm wide on every piece, so that distance can be read from a single picture (Matt, 1 January)."""
import json

import numpy as np

from so101 import arm_planner as planner

STEP, CLEAR, RULER = 2, 60, 2  # Pixels between rays, in a 640 x 480 picture; visible pixels from which a stud or tube is clear (15 in the policy's 320 x 240); so many clear ones of a piece make a ruler, their spacing as well as their width.


def kind_of(shape):
    """``stud`` (also hollow), ``tube`` (round ones and the thin pins under pieces one stud wide) or None, by the measures all pieces share."""
    radius = round(shape.get('radius_m', shape.get('outer_radius_m', 0.)) * 1e3, 1)
    if shape['kind'] == 'cylinder':
        return {2.4: 'stud', 1.6: 'tube'}.get(radius)
    if shape['kind'] == 'annular_tube':
        return {2.4: 'stud', 3.2: 'tube'}.get(radius)
    return None


def has_ruler(raw):
    return sum(kind_of(shape) is not None for shape in json.loads(raw)['shapes']) >= RULER


class Rulers(planner.WristView):
    def __init__(self, arm, scene):
        super().__init__(arm, scene)
        self.parts = scene.parts
        focal = 240 / np.tan(np.radians(self.model.cam_fovy[self.camera]) / 2)
        x, y = np.meshgrid(np.arange(1, 640, STEP), np.arange(1, 480, STEP))
        rays = np.c_[(x.ravel() - 320) / focal, -(y.ravel() - 240) / focal, -np.ones(x.size)]
        self.fine = rays / np.linalg.norm(rays, axis=1)[:, None]

    def look(self, q, poses, target):
        """Pixels of a 640 x 480 picture: of the whole piece, of its studs and its tubes, and how many of each are clear."""
        self.data.qpos[self.joints] = q
        self.data.mocap_pos[self.mocap], self.data.mocap_quat[self.mocap] = poses[:, :3], poses[:, 3:]
        self.mj.mj_fwdPosition(self.model, self.data)
        turn, hit, distance = self.data.cam_xmat[self.camera].reshape(3, 3), np.full(len(self.fine), -1, np.int32), np.zeros(len(self.fine))
        self.mj.mj_multiRay(self.model, self.data, self.data.cam_xpos[self.camera], (self.fine @ turn.T).ravel(), np.array([1, 1, 1, 0, 0, 0], np.uint8), True, self.model.body('camera_mount').id, hit, distance, None, len(self.fine), 10.)
        body = self.model.body(f'piece{target}').id
        first, kinds = int(self.model.body_geomadr[body]), [kind_of(shape) for shape in json.loads(self.parts[target])['shapes']]
        mine = hit[(hit >= first) & (hit < first + len(kinds))] - first
        seen = np.bincount(mine, minlength=len(kinds)) * STEP * STEP
        out = dict(piece_px=int(seen.sum()))
        for name in ('stud', 'tube'):
            some = seen[[kind == name for kind in kinds]]
            out[f'{name}_px'], out[f'{name}s_clear'] = int(some.sum()), int((some >= CLEAR).sum())
        return out


def is_ruler(look):
    return max(look['studs_clear'], look['tubes_clear']) >= RULER
