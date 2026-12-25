"""Draws an arm and a pile from recorded poses with MuJoCo's rasteriser: no GPU, no physics, real part and arm surfaces.

Made for showing two hands in one picture. Pieces are pale and the target is green, so that the colours of the hands
carry the meaning; of the arm only the forearm and the hand are drawn. ``blend`` lays several pictures over each other.
"""
import json
import os
from pathlib import Path
import zipfile

given = os.environ.get('MUJOCO_GL')
os.environ.setdefault('MUJOCO_GL', 'egl')  # Read once, when mujoco is imported.

import cv2
import mujoco
import numpy as np

if given is None:
    del os.environ['MUJOCO_GL']  # Others in this process decide by it whether they can render.

PROFILES = Path(__file__).with_name('renderer_profiles')
LDRAW = '/mnt/dockyard/lego-robot-data/data/catalog/source'
TARGET, TABLE, WALL = (.08, .72, .22), (.74, .75, .76), (.62, .60, .57)
PALE = ((.96, .90, .58), (.95, .76, .79), (.83, .76, .92), (.90, .81, .68), (.97, .97, .97), (.76, .62, .60))  # Nothing like the hands' orange and blue or the target's green.
ARM_GROUP, FAR_GROUP = 2, 3  # The hand with the forearm, and the rest of the arm, which is left out.
FAR_LINKS = (-1, 0, 1)


class Shapes:
    """Triangles of LDraw parts, without their colours or prints."""

    def __init__(self, root=None):
        self.archive = zipfile.ZipFile(Path(root or os.environ.get('SO101_LDRAW_SOURCE', LDRAW)) / 'complete.zip')
        self.names, self.cache = {name.lower().removeprefix('ldraw/'): name for name in self.archive.namelist()}, {}

    def faces(self, name):
        name = name.replace('\\', '/').lower()
        key = next(k for k in ('parts/' + name, 'p/' + name, name) if k in self.names)
        if key not in self.cache:
            self.cache[key] = self.read(self.archive.read(self.names[key]).decode('utf-8-sig', errors='replace'))
        return self.cache[key]

    def read(self, text):
        found, clockwise, inverted = [], False, False
        for words in map(str.split, text.splitlines()):
            if words[:2] == ['0', 'BFC']:
                clockwise = 'CW' in words or clockwise and 'CCW' not in words
                inverted = inverted or 'INVERTNEXT' in words
            elif words and words[0] == '1':
                numbers = np.array(words[2:14], float)
                turn, corners = numbers[3:].reshape(3, 3), self.faces(' '.join(words[14:]))
                corners = corners @ turn.T + numbers[:3]
                found.append(corners[:, ::-1] if (np.linalg.det(turn) < 0) != inverted else corners)
                inverted = False
            elif words and words[0] in ('3', '4'):
                corners = np.array(words[2:2 + 3 * int(words[0])], float).reshape(-1, 3)
                corners = corners[[[0, 1, 2]]] if len(corners) == 3 else corners[[[0, 1, 2], [0, 2, 3]]]
                found.append(corners[:, ::-1] if clockwise else corners)
        return np.concatenate(found) if found else np.empty((0, 3, 3))

    def part(self, part):
        frame = part['frame']
        corners = self.faces(part['part_id'] + '.dat') @ np.asarray(frame['ldraw_to_body'], float).T * frame['metres_per_ldu']
        return corners[np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) > 1e-12]


def quaternion(turn):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.asarray(turn, float).ravel())
    return q


class PosePicture:
    def __init__(self, parts, walls, target, width=960, height=720, shapes=None, fine=True):
        self.width, self.height, self.count, self.target = width, height, len(parts), target
        spec, shapes = mujoco.MjSpec(), shapes or Shapes()
        spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
        spec.visual.quality.shadowsize, spec.visual.quality.offsamples = (8192, 8) if fine else (2048, 2)  # On a CPU the fine one takes seconds a picture.
        spec.visual.headlight.ambient, spec.visual.headlight.diffuse, spec.visual.headlight.specular = [.46] * 3, [.25] * 3, [.05] * 3
        spec.stat.extent, spec.stat.center = .5, [.2, 0, 0]
        spec.add_texture(name='sky', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, width=64, height=384, rgb1=[.86, .87, .88], rgb2=[.86, .87, .88])
        spec.visual.map.znear, spec.visual.map.zfar, spec.visual.map.shadowclip = .02, 12., 3.
        # The only light with a shadow is weak and hangs straight above, so a faint shadow right below the hand shows its height.
        spec.worldbody.add_light(pos=[.2, 0., 1.2], dir=[0., .02, -1.], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True, diffuse=[.13] * 3, specular=[.05] * 3)
        spec.worldbody.add_light(pos=[.05, -.35, 1.1], dir=[.3, .5, -1.], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=False, diffuse=[.26] * 3, specular=[.12] * 3)
        spec.worldbody.add_light(pos=[.5, .6, 1.], dir=[-.3, -.6, -1.], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=False, diffuse=[.18] * 3, specular=[0] * 3)
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, .1], pos=[0, 0, -.003], rgba=[*TABLE, 1])
        for centre, half, turn in ((*wall, [1, 0, 0, 0])[:3] for wall in walls):
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=half, pos=centre, quat=turn, rgba=[*WALL, 1])
        known = set()
        for i, part in enumerate(parts):
            name = part['part_id'] + json.dumps(part['frame'], sort_keys=True)
            if name not in known:
                self.mesh(spec, name, shapes.part(part))
                known.add(name)
            body = spec.worldbody.add_body(name=f'piece{i}', mocap=True)
            body.add_geom(name=f'piece{i}', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, rgba=[*(TARGET if i == target else PALE[i % len(PALE)]), 1])
        with np.load(PROFILES / 'dense_arm_visual_v1.npz', allow_pickle=False) as rig:
            self.rig = json.loads(rig['meta'].item())
            links = {link: spec.worldbody if link < 0 else spec.worldbody.add_body(name=f'link{link}', mocap=True) for link in range(-1, len(self.rig['links']))}
            for g in self.rig['geoms']:
                if g['kind'] == 'plane':
                    continue
                place = dict(name=f"arm{g['id']}", pos=g['pos'], quat=quaternion(g['rot']), group=FAR_GROUP if g['link'] in FAR_LINKS else ARM_GROUP, rgba=[*g['color'], 1])
                if g['kind'] == 'mesh':
                    self.mesh(spec, f"arm{g['id']}", rig[f"v{g['id']}"][rig[f"f{g['id']}"]])
                    links[g['link']].add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"arm{g['id']}", **place)
                else:
                    kind = dict(box=mujoco.mjtGeom.mjGEOM_BOX, cylinder=mujoco.mjtGeom.mjGEOM_CYLINDER)[g['kind']]
                    links[g['link']].add_geom(type=kind, size=(list(g['size']) + [0, 0])[:3], **place)
        for link, pose in [(self.rig['camera']['link'], self.rig['camera'])]:
            links[link].add_camera(name='wrist', pos=pose['pos'], quat=quaternion(pose['rot']), fovy=self.rig['wrist_fovy'])
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.pieces = [self.model.body(f'piece{i}').mocapid[0] for i in range(len(parts))]
        self.links = [self.model.body(f'link{i}').mocapid[0] for i in range(len(self.rig['links']))]
        self.arm = [(self.model.geom(f"arm{g['id']}").id, np.array(g['color'][:3])) for g in self.rig['geoms'] if g['kind'] != 'plane']
        self.moving = {self.model.geom(f"arm{g['id']}").id for g in self.rig['geoms'] if g['link'] >= 0}
        self.target_geom = self.model.geom(f'piece{target}').id
        self.renderer = mujoco.Renderer(self.model, height, width)
        self.camera = mujoco.MjvCamera()

    @staticmethod
    def mesh(spec, name, corners):
        points, faces = np.unique(np.round(corners.reshape(-1, 3), 7), axis=0, return_inverse=True)
        faces = faces.reshape(-1, 3)
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
        spec.add_mesh(name=name, uservert=points.ravel(), userface=faces.ravel(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)

    def look(self, target, distance, azimuth, elevation, fov=35.):
        self.camera.type, self.camera.lookat[:] = mujoco.mjtCamera.mjCAMERA_FREE, target
        self.camera.distance, self.camera.azimuth, self.camera.elevation = distance, azimuth, elevation
        self.model.vis.global_.fovy = fov

    def pose(self, bodies, links, colour=None):
        """Place everything. ``colour`` tints the arm; its dark motors stay darker."""
        bodies, links = np.asarray(bodies, float), np.asarray(links, float)
        self.data.mocap_pos[self.pieces], self.data.mocap_quat[self.pieces] = bodies[:, :3], bodies[:, 3:]
        self.data.mocap_pos[self.links], self.data.mocap_quat[self.links] = links[:, :3], links[:, 3:]
        for geom, own in self.arm:
            self.model.geom_rgba[geom, :3] = own if colour is None else np.asarray(colour) * (1. if own.mean() > .5 else .7)
        mujoco.mj_forward(self.model, self.data)

    def picture(self, arm=True):
        self.options = mujoco.MjvOption()
        self.options.geomgroup[ARM_GROUP] = arm
        self.renderer.update_scene(self.data, self.camera, self.options)
        return self.renderer.render().copy()

    def which(self, arm=True):
        """The geom seen in each pixel, -1 for none, with the arm or as if it were not there."""
        self.options = mujoco.MjvOption()
        self.options.geomgroup[ARM_GROUP] = arm
        self.renderer.enable_segmentation_rendering()
        try:
            self.renderer.update_scene(self.data, self.camera, self.options)
            seen = self.renderer.render()
        finally:
            self.renderer.disable_segmentation_rendering()
        return np.where(seen[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seen[..., 0], -1)

    def pixels(self, points):
        """Where world points lie in the picture last drawn."""
        eyes = self.renderer.scene.camera  # Two, for stereo; the picture is taken from between them.
        forward, up, top = np.asarray(eyes[0].forward), np.asarray(eyes[0].up), eyes[0].frustum_top
        way = np.asarray(points, float) - (np.asarray(eyes[0].pos) + eyes[1].pos) / 2
        depth, scale = way @ forward, self.height / 2 * eyes[0].frustum_near / top
        return np.stack([self.width / 2 + way @ np.cross(forward, up) / depth * scale, self.height / 2 - way @ up / depth * scale], 1)

    def wrist(self):
        """What the wrist camera sees of the posed state, in this renderer's plain look."""
        self.renderer.update_scene(self.data, 'wrist')
        return self.renderer.render().copy()

    def close(self):
        self.renderer.close()


def blend(pictures):
    """The plain average: whatever all pictures share stays as it is, and what only one shows is half transparent for two."""
    return np.mean([np.asarray(p, np.float32) for p in pictures], 0).round().astype(np.uint8)


def edge(picture, mask, colour, thickness=2):
    """Outline a mask in full colour, so a transparent hand keeps a clear shape."""
    outlines, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(picture, [o for o in outlines if cv2.contourArea(o) > 30], -1, colour, thickness, cv2.LINE_AA)
