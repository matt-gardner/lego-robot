"""One wrist-camera scene per process, for any pile and any robot state.

The scene is built and traced once. After that nothing is rebuilt:

* ``set_pile`` replaces the triangles of the ``bodies`` mesh.
* ``pose`` places every body, robot link, wall and the camera.
* ``rgb`` path-traces the posed state.
* ``visible`` answers visibility for many states in one batch of ray queries,
  independently of the posed state.

All bodies share one material, whose colour comes from a palette texture, so the
number of parts or piles never changes the compiled program. Unused triangles
have zero area and cannot be hit. Nothing here knows about recordings: a caller
passes body and link poses, from a recording or from a running simulation.
"""
from functools import lru_cache
import json
import os
from pathlib import Path
import zipfile

import drjit as dr
import mitsuba as mi
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from so101.dense_planar_print import SUPPORTED, printed_group
from so101.live_dense_photo import DEFAULT_LDRAW, PROFILES, _Library, _linear, _sensor, _transform

WIDTH, HEIGHT = 320, 240
WALLS = 8  # Most walls one pile can have.
PROFILE = json.loads((PROFILES / 'pile_pathtrace_v1.json').read_text())
# Matt chose 256 after comparing 1024 independent samples with 512, 256 and 128 (docs/WRIST_RENDERER.md).
SAMPLES, SAMPLER = 256, 'multijitter'
CORNERS = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
BOX_FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def rotations(wxyz):
    return Rotation.from_quat(np.roll(np.asarray(wxyz, float), -1, axis=-1)).as_matrix()


def box_triangles(half):
    """Twelve triangles whose normals point out; plastic is black from behind."""
    v = ((CORNERS * 2 - 1) * half)[BOX_FACES]
    inward = (np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]) * v.mean(1)).sum(1) < 0
    v[inward] = v[inward][:, ::-1]
    return v


class Palette:
    """Exact linear colours as texels, looked up without filtering."""
    SIZE = 4096

    def __init__(self):
        # The mean only sets how often the material samples its glossy lobe, never the expected colour.
        self.data = np.full((2, self.SIZE, 3), .4, np.float32)
        self.index = {}

    def uv(self, colors):
        keys, which = np.unique(np.asarray(colors, np.float32), axis=0, return_inverse=True)
        slots = []
        for key in map(tuple, keys):
            if key not in self.index:
                if len(self.index) == self.SIZE:
                    raise ValueError('palette is full')
                self.data[:, len(self.index)] = key
                self.index[key] = len(self.index)
            slots.append(self.index[key])
        column = np.asarray(slots)[which.ravel()]
        return np.repeat(np.stack([(column + .5) / self.SIZE, np.full(len(column), .25)], 1)[:, None], 3, axis=1).astype(np.float32)


def _mesh(name, count, bsdf):
    props = mi.Properties()
    props['bsdf'] = bsdf
    mesh = mi.Mesh(name, count * 3, count, props, has_vertex_normals=False, has_vertex_texcoords=True)
    pars = mi.traverse(mesh)
    pars['faces'] = np.arange(count * 3, dtype=np.uint32)
    pars['vertex_positions'] = np.zeros(count * 9, np.float32)
    pars['vertex_texcoords'] = np.zeros(count * 6, np.float32)
    pars.update()
    return mesh


def _filled(name, triangles, uv, bsdf):
    mesh = _mesh(name, len(triangles), bsdf)
    pars = mi.traverse(mesh)
    pars['vertex_positions'] = np.asarray(triangles, np.float32).ravel()
    pars['vertex_texcoords'] = np.asarray(uv, np.float32).ravel()
    pars.update()
    return mesh


class PartLibrary:
    """Decoded part geometry, kept for the life of the process."""

    def __init__(self):
        root = Path(os.environ.get('SO101_LDRAW_SOURCE', DEFAULT_LDRAW))
        self.archive = zipfile.ZipFile(root / 'complete.zip')
        self.ldraw = _Library(self.archive, root)
        self.palette = Palette()
        self.cache, self.images, self.hulls = {}, {}, {}
        for name in sorted(SUPPORTED):
            self._printed(name, dict(ldraw_to_body=np.eye(3), metres_per_ldu=1.))

    def _printed(self, name, frame):
        solid = []
        group = printed_group(self.ldraw, name, frame, PROFILE, lambda _, v, c, p: solid.append((v, np.broadcast_to(np.reshape(c, (-1, 3))[0], (len(v), 3)))))
        pars = mi.traverse(group['print'])
        faces = np.array(pars['faces']).reshape(-1, 3)
        if name not in self.images:
            self.images[name] = np.array(pars['bsdf.diffuse_reflectance.data'])
        return (np.concatenate([v for v, _ in solid]), np.concatenate([c for _, c in solid]),
                np.array(pars['vertex_positions']).reshape(-1, 3)[faces], np.array(pars['vertex_texcoords']).reshape(-1, 2)[faces])

    def part(self, name, frame):
        """``(triangles, palette uv, printed triangles, printed uv)``."""
        key = name, json.dumps(frame, sort_keys=True)
        if key not in self.cache:
            if name in SUPPORTED:
                triangles, colors, printed, uv = self._printed(name, frame)
            else:
                triangles, colors = self.ldraw.part(name, frame)
                printed, uv = np.zeros((0, 3, 3)), np.zeros((0, 3, 2))
            self.cache[key] = triangles.astype(np.float32), self.palette.uv(colors), printed.astype(np.float32), uv
        return self.cache[key]


    def hull(self, part):
        """Convex hull vertices of the part's LDraw surface, for full-extent boxes."""
        key = part['part_id'], json.dumps(part['frame'], sort_keys=True)
        if key not in self.hulls:
            if part['part_id'] in SUPPORTED:
                solid, _, printed, _ = self._printed(part['part_id'], part['frame'])
                triangles = np.concatenate([solid, printed])
            else:
                triangles, _ = self.ldraw.part(part['part_id'], part['frame'])
            vertices = np.unique(triangles.reshape(-1, 3), axis=0)
            self.hulls[key] = vertices[ConvexHull(vertices).vertices]
        return self.hulls[key]


class Cells:
    """Local geometry of several objects, spread out so a ray clipped to one object's box meets only that object."""

    def __init__(self, items, z):
        low = np.array([v.reshape(-1, 3).min(0) for v in items])
        high = np.array([v.reshape(-1, 3).max(0) for v in items])
        size = (high - low).max() * 1.1 + .01
        side = int(np.ceil(np.sqrt(len(items))))
        grid = np.stack([np.arange(len(items)) % side - side // 2, np.arange(len(items)) // side - side // 2, np.zeros(len(items))], 1) * size + [0, 0, z]
        self.shift = grid - (low + high) / 2
        self.low, self.high = low - 1e-5, high + 1e-5
        self.center, self.radius = (low + high) / 2, np.linalg.norm(high - low, axis=1) / 2
        self.triangles = np.concatenate([v + s for v, s in zip(items, self.shift)]).astype(np.float32)


class WristRenderer:
    def __init__(self, *, samples=SAMPLES, sampler=SAMPLER, capacity=225_000, print_capacity=64, keep_piles=0):
        """``keep_piles`` recent piles stay on the GPU, about 25 MB each, for a caller that goes back and forth between them."""
        self.keep_piles = keep_piles
        mi.set_variant('metal_ad_rgb')
        if mi.variant() != 'metal_ad_rgb':
            raise RuntimeError('Renderer variant mismatch')
        self.profile = dict(PROFILE, samples=samples)
        self.sampler = sampler
        self.library = PartLibrary()
        self.capacity, self.print_capacity = capacity, print_capacity
        self.pile = self.shown = None
        self._build()

    # --- construction, once per process -------------------------------------------------

    def _build(self):
        self.kept = {}  # Sized for this build.
        p, T = self.profile, mi.ScalarTransform4f
        palette = self.library.palette

        def plastic(texture):
            return mi.load_dict({'type': 'roughplastic', 'alpha': p['plastic_roughness'], 'int_ior': p['plastic_ior'], 'diffuse_reflectance': texture})

        self.material = plastic({'type': 'bitmap', 'bitmap': mi.Bitmap(palette.data.copy()), 'raw': True, 'filter_type': 'nearest', 'wrap_mode': 'clamp'})
        # Compaction would wait for the GPU twice on every pose.
        scene = {'type': 'scene', 'compact_acceleration_structures': False, 'integrator': {'type': 'path', 'max_depth': p['max_depth'], 'rr_depth': 5},
                 'env': {'type': 'constant', 'radiance': p['environment_radiance']},
                 'key': {'type': 'rectangle', 'to_world': T.look_at(origin=p['key_origin'], target=[.22, 0, -.003], up=[0, 1, 0]) @ T.scale([p['key_half_size']] * 2 + [1]),
                         'emitter': {'type': 'area', 'radiance': p['key_radiance']}}}
        if self.profile['samples'] > 512:
            scene['integrator']['samples_per_pass'] = 256  # Bounds transient path storage.
        links, world, self.small = {}, [], []
        with np.load(PROFILES / 'dense_arm_visual_v1.npz', allow_pickle=False) as rig:
            self.rig = json.loads(rig['meta'].item())
            for g in self.rig['geoms']:
                rgb = _linear(np.array(g['color'], np.float32))
                rot, pos = np.asarray(g['rot'], float), np.asarray(g['pos'], float)
                bsdf = {'type': 'roughplastic', 'alpha': p['plastic_roughness'], 'diffuse_reflectance': {'type': 'rgb', 'value': rgb.tolist()}}
                if g['kind'] == 'mesh':
                    triangles = rig[f"v{g['id']}"][rig[f"f{g['id']}"]] @ rot.T + pos
                    links.setdefault(g['link'], []).append((triangles, palette.uv(np.broadcast_to(rgb, (len(triangles), 3)))))
                    continue
                if g['kind'] == 'plane':
                    if g['link'] >= 0:
                        raise ValueError('the table must not move')
                    scene['table'] = {'type': 'rectangle', 'to_world': _transform(rot, pos) @ T.scale([2, 2, 1]),
                                      'bsdf': {**bsdf, 'alpha': p['table_roughness'], 'diffuse_reflectance': {'type': 'rgb', 'value': p['table_linear_rgb']}}}
                    world.append(np.array([[[-2, -2, 0], [2, -2, 0], [2, 2, 0]], [[-2, -2, 0], [2, 2, 0], [-2, 2, 0]]], float) @ rot.T + pos)
                    continue
                if g['kind'] == 'box':
                    shape, triangles = {'type': 'cube', 'to_world': T.scale(g['size'])}, box_triangles(np.asarray(g['size']))
                elif g['kind'] == 'cylinder':
                    radius, half = g['size'][:2]
                    shape = {'type': 'cylinder', 'p0': [0, 0, -half], 'p1': [0, 0, half], 'radius': radius}
                    a = np.linspace(0, 2 * np.pi, 257)
                    ring = np.stack([radius * np.cos(a), radius * np.sin(a)], 1)
                    lo, hi = np.c_[ring, np.full(257, -half)], np.c_[ring, np.full(257, half)]
                    triangles = np.concatenate([np.stack([lo[:-1], lo[1:], hi[1:]], 1), np.stack([lo[:-1], hi[1:], hi[:-1]], 1)])
                else:
                    raise ValueError(g['kind'])
                scene[f"small_group_{g['id']}"] = {'type': 'shapegroup', 'object': {**shape, 'bsdf': bsdf}}
                scene[f"small{g['id']}"] = {'type': 'instance', 'group': {'type': 'ref', 'id': f"small_group_{g['id']}"}}
                self.small.append((g['id'], g['link'], rot, pos, triangles))
        self.moving = sorted(k for k in links if k >= 0)
        for link, items in links.items():
            mesh = _filled('link', np.concatenate([v for v, _ in items]), np.concatenate([c for _, c in items]), self.material)
            if link < 0:
                world += [v for v, _ in items]
            # The fixed base is an instance too: loose meshes are rebuilt together whenever the bodies move.
            scene[f'link_group_{link}'] = {'type': 'shapegroup', 'object': mesh}
            scene[f'link{link}'] = {'type': 'instance', 'group': {'type': 'ref', 'id': f'link_group_{link}'}}
        scene['bodies'] = _mesh('bodies', self.capacity, self.material)
        scene['prints'] = _mesh('prints', self.print_capacity, plastic({'type': 'bitmap', 'bitmap': mi.Bitmap(self._atlas()), 'raw': True, 'filter_type': 'bilinear', 'wrap_mode': 'clamp'}))
        scene['walls'] = _mesh('walls', WALLS * 12, mi.load_dict({'type': 'roughplastic', 'alpha': .16, 'diffuse_reflectance': {'type': 'rgb', 'value': [.25, .23, .2]}}))
        scene['sensor'] = {**_sensor(self.rig['wrist_fovy'], WIDTH, HEIGHT), 'sampler': {'type': self.sampler, 'sample_count': self.profile['samples']}}
        self.scene = mi.load_dict(scene, optimize=False)
        self.pars = mi.traverse(self.scene)
        self.palette_key = next(k for k in self.pars.keys() if k.endswith('.diffuse_reflectance.data') and self.pars[k].shape[1] == Palette.SIZE)
        self.palette_used = -1
        self.trace_graph = dr.freeze(lambda scene, seed, samples=self.profile['samples']: mi.render(scene, sensor=0, spp=samples, seed=seed), limit=4)

        key = scene['key']['to_world']
        corners = np.array([np.asarray(key @ mi.ScalarPoint3f(x, y, 0)).ravel() for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        world.append(corners[[[0, 1, 2], [0, 2, 3]]])
        # Query objects are ordered: bodies, walls, links, small robot shapes, world.
        self.static_items = [np.concatenate([v for v, _ in links[k]]) for k in self.moving] + [t for *_, t in self.small] + [np.concatenate(world)]
        self.static_cells = Cells(self.static_items[:-1], 3.)
        self.world_box = self.static_items[-1].reshape(-1, 3)

        sensor = mi.load_dict({**_sensor(self.rig['wrist_fovy'], WIDTH, HEIGHT), 'to_world': T.look_at(origin=[0, 0, 0], target=[0, 0, -1], up=[0, 1, 0])})
        yy, xx = np.mgrid[:HEIGHT, :WIDTH]
        rays, _ = sensor.sample_ray(0, .5, mi.Point2f((xx.ravel() + .5) / WIDTH, (yy.ravel() + .5) / HEIGHT), mi.Point2f(.5))
        self.ray_o, self.ray_d = np.array(rays.o).T.astype(float), np.array(rays.d).T.astype(float)
        self._pixel_rays = mi.Vector3f(self.ray_o.T.astype(np.float32)), mi.Vector3f(self.ray_d.T.astype(np.float32))

    def _atlas(self):
        """Every supported printed face in one texture, with a repeated border so filtering cannot mix two prints."""
        self.print_slots = {}
        names = sorted(self.library.images)
        images = [np.pad(self.library.images[n], ((1, 1), (1, 1), (0, 0)), mode='edge') for n in names]
        atlas = np.zeros((max(i.shape[0] for i in images), sum(i.shape[1] for i in images), 3), np.float32)
        x = 0
        for name, image in zip(names, images):
            h, w = image.shape[:2]
            atlas[:h, x:x + w] = image
            self.print_slots[name] = x + 1, 1, w - 2, h - 2, atlas.shape[1], atlas.shape[0]
            x += w
        return atlas

    # --- piles ---------------------------------------------------------------------------

    def _prepare(self, parts):
        geometry = [self.library.part(p['part_id'], p['frame']) for p in parts]
        counts = [len(g[0]) for g in geometry]
        solid, printed = sum(counts), sum(len(g[2]) for g in geometry)
        if solid > self.capacity or printed > self.print_capacity:
            # Rare: build and trace once more with room for this pile.
            self.capacity = max(self.capacity, solid * 5 // 4)
            self.print_capacity = max(self.print_capacity, printed * 2)
            self.__dict__.pop('query', None)  # The first pile may already be too large.
            self._build()
        return geometry, counts

    def set_pile(self, key, parts, static_boxes):
        """Show these parts. ``key`` names the part list; walls may differ between calls with one key."""
        if len(static_boxes) > WALLS:
            raise ValueError(f'a pile can have at most {WALLS} walls')
        self.static_boxes = [(np.asarray(b[0], float), np.asarray(b[1], float), rotations(b[2] if len(b) > 2 else [1, 0, 0, 0])) for b in static_boxes]
        walls = tuple(tuple(half) for _, half, _ in self.static_boxes)
        changed = self.pile != (key, walls)
        ready = self.kept.pop((key, walls), None) if changed else None
        if changed and ready is None:
            geometry, counts = self._prepare(parts)
        placed = np.zeros((WALLS, 12, 3, 3), np.float32)
        for i, (centre, half, rot) in enumerate(self.static_boxes):
            placed[i] = box_triangles(half) @ rot.T + centre
        self.pars['walls.vertex_positions'] = placed.ravel()
        if not changed:
            return False
        if ready is None:
            ready = self._ready(parts, geometry, counts, walls)
        if self.keep_piles:
            self.kept[key, walls] = ready  # Last in line again.
            while len(self.kept) > self.keep_piles:
                self.kept.pop(next(iter(self.kept)))
        if self.palette_used != len(self.library.palette.index):
            self.pars[self.palette_key] = mi.TensorXf(self.library.palette.data)
            self.palette_used = len(self.library.palette.index)
        self.pars['bodies.vertex_texcoords'], self.pars['prints.vertex_texcoords'] = ready['uv'], ready['print_uv']
        self.meshes, self.body_count = ready['meshes'], len(parts)
        self._show_query(*ready['query'])
        self.pile = key, walls
        return True

    def _ready(self, parts, geometry, counts, walls):
        """Everything about a pile that does not depend on its pose, on the GPU."""
        n, total = len(parts), sum(counts)

        def fill(size, arrays, tail):
            out = np.zeros((size, *tail), np.float32)
            joined = np.concatenate(arrays)
            out[:len(joined)] = joined
            return out

        local = fill(self.capacity, [g[0] for g in geometry], (3, 3))
        body = np.zeros(self.capacity, np.uint32)
        body[:total] = np.repeat(np.arange(n), counts)
        uv = mi.Float(fill(self.capacity, [g[1] for g in geometry], (3, 2)).ravel())
        printed = fill(self.print_capacity, [g[2] for g in geometry], (3, 3))
        owner = np.zeros(self.print_capacity, np.uint32)
        owner[:sum(len(g[2]) for g in geometry)] = np.repeat(np.arange(n), [len(g[2]) for g in geometry])
        uvs = []
        for part, g in zip(parts, geometry):
            if len(g[3]):
                x, y, w, h, W, H = self.print_slots[part['part_id']]
                uvs.append((np.clip(g[3], 0, 1) * [w, h] + [x, y]) / [W, H])
            else:
                uvs.append(g[3])
        print_uv = mi.Float(fill(self.print_capacity, uvs, (3, 2)).ravel())
        meshes = {name: (mi.Point3f(v.reshape(-1, 3).T), mi.UInt32(np.repeat(j, 3))) for name, v, j in (('bodies', local, body), ('prints', printed, owner))}
        query = self._query_arrays([np.concatenate([g[0], g[2]]) for g in geometry] + [box_triangles(h) for h in walls])
        dr.eval(meshes, uv, print_uv)
        return dict(uv=uv, print_uv=print_uv, meshes=meshes, query=query)

    def _query_arrays(self, items):
        cells = Cells(items, 6.)
        triangles = np.zeros((self.capacity + self.print_capacity + WALLS * 12, 3, 3), np.float32)
        triangles[:len(cells.triangles)] = cells.triangles
        world_low, world_high = self.world_box.min(0) - 1e-5, self.world_box.max(0) + 1e-5
        s, placed = self.static_cells, mi.Float(triangles.ravel())
        dr.eval(placed)
        return placed, dict(
            boxes_low=np.concatenate([cells.low, s.low, [world_low]]),
            boxes_high=np.concatenate([cells.high, s.high, [world_high]]),
            shifts=np.concatenate([cells.shift, s.shift, [[0, 0, 0]]]),
            centers=np.concatenate([cells.center, s.center, [(world_low + world_high) / 2]]),
            radii=np.concatenate([cells.radius, s.radius, [np.inf]]))

    def _show_query(self, triangles, tables):
        if not hasattr(self, 'query'):
            material, size = mi.load_dict({'type': 'diffuse'}), dr.width(triangles) // 9
            fixed = np.concatenate([self.static_cells.triangles, self.static_items[-1].astype(np.float32)])
            self.query = mi.load_dict({'type': 'scene', 'compact_acceleration_structures': False, 'pile': _filled('pile', np.array(triangles).reshape(-1, 3, 3), np.zeros((size, 3, 2)), material),
                                       'fixed': _filled('fixed', fixed, np.zeros((len(fixed), 3, 2)), material)}, optimize=False)
            self.query_pars = mi.traverse(self.query)
        else:
            self.query_pars['pile.vertex_positions'] = triangles
            self.query_pars.update()
        self.__dict__.update(tables)

    # --- one posed state -----------------------------------------------------------------

    def camera(self, links):
        """Wrist camera origin and right/up/back basis for ``[..., L, 7]`` link poses."""
        cam = self.rig['camera']
        link = np.asarray(links, float)[..., cam['link'], :]
        rot = rotations(link[..., 3:])
        return link[..., :3] + rot @ np.asarray(cam['pos'], float), rot @ np.asarray(cam['rot'], float)

    def pose(self, bodies, links):
        """Place the current pile, robot and camera."""
        bodies, links = np.asarray(bodies, float), np.asarray(links, float)
        if bodies.shape != (self.body_count, 7):
            raise ValueError('body poses do not match the pile')
        matrices = mi.Float(np.concatenate([rotations(bodies[:, 3:]), bodies[:, :3, None]], 2).astype(np.float32).ravel())
        for name, (v, body) in self.meshes.items():
            m = [dr.gather(mi.Float, matrices, body * 12 + k) for k in range(12)]
            self.pars[f'{name}.vertex_positions'] = dr.ravel(mi.Point3f(*[
                dr.fma(m[4 * r], v.x, dr.fma(m[4 * r + 1], v.y, dr.fma(m[4 * r + 2], v.z, m[4 * r + 3]))) for r in range(3)]))
        rot = rotations(links[:, 3:])
        for k in self.moving:
            self.pars[f'link{k}.to_world'] = _transform(rot[k], links[k, :3])
        for ident, k, r, x, _ in self.small:
            self.pars[f'small{ident}.to_world'] = _transform(rot[k] @ r, links[k, :3] + rot[k] @ x)
        origin, basis = self.camera(links)
        self.pars['sensor.to_world'] = mi.ScalarTransform4f.look_at(origin=origin, target=origin - basis[:, 2], up=basis[:, 1])
        self.pars.update()

    def trace(self, seed):
        """Start path-tracing the posed state without waiting. The seed is an input of the compiled program, not a constant in it."""
        pixels = self.trace_graph(self.scene, dr.opaque(mi.UInt32, seed))
        dr.eval(pixels)
        return pixels

    def rgb(self, seed):
        return self.image(self.trace(seed))

    def image(self, pixels):
        """Wait for a trace and convert it to 8-bit sRGB."""
        return np.array(mi.Bitmap(pixels * self.profile['exposure_gain']).convert(
            mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.UInt8, srgb_gamma=True), copy=True)

    # --- visibility for many states ------------------------------------------------------

    def _objects(self, bodies, links):
        """World rotation and position of every query object, ``[N, K, 3, 3]`` and ``[N, K, 3]``."""
        n = len(bodies)
        walls = len(self.static_boxes)
        walls_r = np.broadcast_to(np.array([r for *_, r in self.static_boxes]).reshape(walls, 3, 3), (n, walls, 3, 3))
        walls_x = np.broadcast_to(np.array([c for c, *_ in self.static_boxes]).reshape(walls, 3), (n, walls, 3))
        link_r = rotations(links[..., 3:])
        small_r = [link_r[:, k] @ r for _, k, r, _, _ in self.small]
        small_x = [links[:, k, :3] + link_r[:, k] @ x for _, k, _, x, _ in self.small]
        rot = np.concatenate([rotations(bodies[..., 3:]), walls_r, link_r[:, self.moving], np.stack([*small_r, np.broadcast_to(np.eye(3), (n, 3, 3))], 1)], 1)
        pos = np.concatenate([bodies[..., :3], walls_x, links[:, self.moving, :3], np.stack([*small_x, np.zeros((n, 3))], 1)], 1)
        return rot, pos

    def _cast(self, state, obj, pixel, limit, closest):
        """Trace pixel rays of ``state`` against one object each. Returns distance, or whether anything is nearer than ``limit``."""
        rot, pos, origin, basis = self._states
        k = rot.shape[1]
        # Camera rays expressed in the object's own frame, moved to its cell.
        to_local = np.einsum('nkji,njl->nkil', rot, basis, optimize=True).reshape(-1, 9)
        base = (np.einsum('nkji,nkj->nki', rot, origin[:, None] - pos, optimize=True) + self.shifts).reshape(-1, 3)
        boxes = np.concatenate([self.boxes_low + self.shifts, self.boxes_high + self.shifts], 1)
        table = np.concatenate([to_local, base, np.tile(boxes, (len(rot), 1))], 1)
        table, index = mi.Float(table.astype(np.float32).ravel()), mi.UInt32((state * k + obj).astype(np.uint32))
        t = [dr.gather(mi.Float, table, index * 18 + j) for j in range(18)]
        px = mi.UInt32(pixel.astype(np.uint32))
        near, ahead = (dr.gather(mi.Vector3f, a, px) for a in self._pixel_rays)
        turn = lambda v: mi.Vector3f(*[t[3 * r] * v.x + t[3 * r + 1] * v.y + t[3 * r + 2] * v.z for r in range(3)])
        d, o = turn(ahead), turn(near) + mi.Vector3f(*t[9:12])
        inverse = dr.rcp(d)
        a, b = (mi.Vector3f(*t[12:15]) - o) * inverse, (mi.Vector3f(*t[15:18]) - o) * inverse
        enter, leave = dr.maximum(dr.max(dr.minimum(a, b)), 0), dr.min(dr.maximum(a, b))
        if limit is not None:
            limit = mi.Float(limit.astype(np.float32))
            leave = dr.minimum(leave, limit)
        active = leave > enter
        ray = mi.Ray3f(mi.Point3f(o + d * enter), d)
        ray.maxt = leave - enter
        if closest:
            hit = self.query.ray_intersect_preliminary(ray, coherent=False, active=active)
            return np.array(dr.select(active & hit.is_valid(), hit.t + enter, dr.inf))
        return np.array(self.query.ray_test(ray, active=active))

    def visible(self, bodies, links, target, disk=None):
        """First-hit masks for ``[N]`` states of the current pile.

        Returns ``[N, 240, 320]`` masks of the target body and, for a ``(x, y, z,
        radius)`` disk, of the part of that disk nothing stands in front of, plus
        the disk's full projection. A pixel counts exactly when the ray through its
        centre meets that thing first, as in a first-hit query of the whole scene.
        """
        state, pixel, limit, role = self._candidates(bodies, links, target, disk)
        n = len(bodies)
        masks = np.zeros((2 if disk else 1, n, HEIGHT * WIDTH), bool)
        clear = self._first(state, pixel, limit, role, target)
        masks[role[clear], state[clear], pixel[clear]] = True
        covered = None
        if disk:
            covered = np.zeros((n, HEIGHT * WIDTH), bool)
            covered[state[role == 1], pixel[role == 1]] = True
            covered = covered.reshape(n, HEIGHT, WIDTH)
        return [m.reshape(n, HEIGHT, WIDTH) for m in masks], covered

    def seen(self, bodies, links, target, disk=None):
        """Whether each mask of ``visible`` has any pixel, ``[N, 1 or 2]``, without tracing them all.

        A sparse set of rays settles most states. Every remaining ray is traced for
        the others, so the answer is the same.
        """
        found = np.zeros((len(bodies), 2 if disk else 1), bool)
        for wanted in (lambda state, pixel, role: pixel % 19 == 0, lambda state, pixel, role: (pixel % 19 != 0) & ~found[state, role]):
            state, pixel, limit, role = self._candidates(bodies, links, target, disk, wanted)
            clear = self._first(state, pixel, limit, role, target)
            found[state[clear], role[clear]] = True
            if found.all():
                break
        return found

    def _candidates(self, bodies, links, target, disk, wanted=None):
        """Rays that could show the target (role 0) or the disk (role 1), grouped by role and state.

        ``wanted(state, pixel, role)`` can drop rays before any work is done on them.
        """
        def window(points, role):
            state, pixel = self._window(points, origin, basis)
            keep = slice(None) if wanted is None else wanted(state, pixel, role)
            return state[keep], pixel[keep]

        bodies, links = np.asarray(bodies, float), np.asarray(links, float)
        n = len(bodies)
        rot, pos = self._objects(bodies, links)
        origin, basis = self.camera(links)
        self._states = rot, pos, origin, basis
        corners = self.boxes_low[target] + CORNERS * (self.boxes_high[target] - self.boxes_low[target])
        state, pixel = window(np.einsum('nij,cj->nci', rot[:, target], corners) + pos[:, None, target], 0)
        limit, role = np.full(len(state), np.inf), np.zeros(len(state), int)
        if disk:
            x, y, z, radius = disk
            square = np.array([[x + a * radius, y + b * radius, z] for a in (-1, 1) for b in (-1, 1)])
            s, q = window(np.broadcast_to(square, (n, 4, 3)), 1)
            turn = basis[s]
            start = origin[s] + np.einsum('pj,pij->pi', self.ray_o[q], turn)
            ahead = np.einsum('pj,pij->pi', self.ray_d[q], turn)
            with np.errstate(divide='ignore', invalid='ignore'):
                along = (z - start[:, 2]) / ahead[:, 2]
                offset = start[:, :2] + along[:, None] * ahead[:, :2] - [x, y]
                inside = (along > 0) & ((offset ** 2).sum(1) <= radius ** 2)
            state, pixel = np.concatenate([state, s[inside]]), np.concatenate([pixel, q[inside]])
            limit = np.concatenate([limit, along[inside] - 1e-4])
            role = np.concatenate([role, np.ones(int(inside.sum()), int)])
        return state, pixel, limit, role

    def _first(self, state, pixel, limit, role, target):
        """Indices of rays that reach their target or disk before anything else."""
        body = np.flatnonzero(role == 0)
        limit = limit.copy()
        if len(body):
            limit[body] = self._cast(state[body], np.full(len(body), target), pixel[body], None, True)
        live = np.flatnonzero(np.isfinite(limit))
        if not len(live):
            return live
        state, pixel, limit, role = state[live], pixel[live], limit[live], role[live]
        ray, obj = self._occluders(state, pixel, limit, role, target)
        clear = np.ones(len(live), bool)
        clear[ray[self._cast(state[ray], obj, pixel[ray], limit[ray], False)]] = False
        return live[clear]

    def _window(self, points, origin, basis):
        """Every pixel whose ray could meet something inside these ``[N, P, 3]`` world points, as ``(state, pixel)``."""
        seen = np.einsum('nji,ncj->nci', basis, points - origin[:, None])
        focal = HEIGHT / 2 / np.tan(np.deg2rad(self.rig['wrist_fovy']) / 2)
        states, pixels = [], []
        for i, xyz in enumerate(seen):
            depth = -xyz[:, 2]
            x0, y0, x1, y1 = 0, 0, WIDTH, HEIGHT
            if depth.min() > 1e-3:
                u, v = xyz[:, 0] / depth * focal + WIDTH / 2, HEIGHT / 2 - xyz[:, 1] / depth * focal
                x0, x1 = (int(z) for z in np.clip([np.floor(u.min()) - 1, np.ceil(u.max()) + 1], 0, WIDTH))
                y0, y1 = (int(z) for z in np.clip([np.floor(v.min()) - 1, np.ceil(v.max()) + 1], 0, HEIGHT))
            elif depth.max() < 0:
                x1 = 0
            index = (np.arange(y0, y1)[:, None] * WIDTH + np.arange(x0, x1)).ravel()
            pixels.append(index)
            states.append(np.full(len(index), i))
        return np.concatenate(states), np.concatenate(pixels)

    def _occluders(self, state, pixel, distance, role, target):
        """Pair each ray with every object whose bounding sphere reaches into its group's cone."""
        rot, pos, origin, basis = self._states
        centers = np.einsum('nkij,kj->nki', rot, self.centers, optimize=True) + pos - origin[:, None]
        length = np.linalg.norm(centers, axis=2)
        rays, objects = [], []
        group = state * 2 + role
        edges = np.flatnonzero(np.diff(group, prepend=-1))  # Rays arrive grouped.
        for a, b in zip(edges, [*edges[1:], len(group)]):
            members = np.arange(a, b)
            i = state[a]
            d = np.einsum('nj,ij->ni', self.ray_d[pixel[a:b]], basis[i])
            axis = d.mean(0) / np.linalg.norm(d.mean(0))
            spread = np.arccos(np.clip(np.einsum('nj,j->n', d, axis).min(), -1, 1))
            with np.errstate(invalid='ignore', divide='ignore'):
                away = np.arccos(np.clip(centers[i] @ axis / length[i], -1, 1))
                size = np.where(length[i] > self.radii, np.arcsin(np.minimum(self.radii / length[i], 1)), np.pi)
            near = (away - size <= spread + 1e-3) & (length[i] - self.radii <= distance[members].max() + .01)
            if role[a] == 0:
                near[target] = False
            found = np.flatnonzero(near)
            rays.append(np.repeat(members, len(found)))
            objects.append(np.tile(found, len(members)))
        return np.concatenate(rays), np.concatenate(objects)


@lru_cache(maxsize=1)
def wrist_renderer(**options):
    """The renderer of this process. It holds one compiled program and is not thread-safe."""
    return WristRenderer(**options)
