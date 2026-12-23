"""Prototype: every body in one world-space mesh with one material. Times tracing, updates and warm RGB."""
import json
from pathlib import Path
import sys
import time
import zipfile

import drjit as dr
import mitsuba as mi
import numpy as np
from scipy.spatial.transform import Rotation

mi.set_variant('metal_ad_rgb')
from so101.live_dense_photo import PROFILES, _Library, _linear, _sensor, _transform
from so101.sft_view import SftView, current
sys.path.insert(0, str(Path(__file__).parent))
from owner_bench import fixed_windows

data, passes = Path(sys.argv[1]), int(sys.argv[2])
root = data / 'sft/revisions' / current(data / 'sft')
view = SftView(root)
p = json.loads((PROFILES / 'pile_pathtrace_v1.json').read_text())
T = mi.ScalarTransform4f
LIMIT = 200_000
PALETTE = 1024
palette = np.full((2, PALETTE, 3), .4, np.float32)
used = {}


def uv(colors, reserve=False):
    keys, which = np.unique(colors, axis=0, return_inverse=True)
    for k in map(tuple, keys):
        if k not in used:
            used[k] = len(used)
            palette[:, used[k]] = k
    column = np.array([used[k] for k in map(tuple, keys)])[which.ravel()]
    return np.stack([np.repeat((column + .5) / PALETTE, 3), np.full(len(column) * 3, .25)], 1).astype(np.float32)


def tick(label, since):
    print(f'{label:32} {time.monotonic() - since:7.3f}', flush=True)
    return time.monotonic()


def mesh(name, vertices, colors, bsdf):
    props = mi.Properties()
    props['bsdf'] = bsdf
    m = mi.Mesh(name, len(vertices) * 3, len(vertices), props, has_vertex_normals=False, has_vertex_texcoords=True)
    pars = mi.traverse(m)
    pars['vertex_positions'] = np.asarray(vertices, np.float32).ravel()
    pars['faces'] = np.arange(len(vertices) * 3, dtype=np.uint32)
    pars['vertex_texcoords'] = uv(colors).ravel()
    pars.update()
    return m


now = time.monotonic()
plastic = mi.load_dict({'type': 'roughplastic', 'alpha': p['plastic_roughness'], 'int_ior': p['plastic_ior'],
                        'diffuse_reflectance': {
    'type': 'bitmap', 'bitmap': mi.Bitmap(np.full((2, PALETTE, 3), .4, np.float32)), 'raw': True, 'filter_type': 'nearest', 'wrap_mode': 'clamp'}})
scene = {'type': 'scene', 'integrator': {'type': 'path', 'max_depth': p['max_depth'], 'rr_depth': 5},
         'env': {'type': 'constant', 'radiance': p['environment_radiance']},
         'key': {'type': 'rectangle', 'to_world': T.look_at(origin=p['key_origin'], target=[.22, 0, -.003], up=[0, 1, 0]) @ T.scale([p['key_half_size']] * 2 + [1]),
                 'emitter': {'type': 'area', 'radiance': p['key_radiance']}}}
if passes > 1:
    scene['integrator']['samples_per_pass'] = 1024 // passes
rig = np.load(PROFILES / 'dense_arm_visual_v1.npz')
meta = json.loads(rig['meta'].item())
links = {}
for g in meta['geoms']:
    rgb = _linear(np.array(g['color'], np.float32))
    bs = {'type': 'roughplastic', 'alpha': p['plastic_roughness'], 'diffuse_reflectance': {'type': 'rgb', 'value': rgb.tolist()}}
    if g['kind'] == 'mesh':
        v = rig[f"v{g['id']}"][rig[f"f{g['id']}"]] @ np.asarray(g['rot']).T + g['pos']
        links.setdefault(g['link'], []).append((v, np.broadcast_to(rgb, (len(v), 3))))
    elif g['kind'] == 'plane':
        scene['table'] = {'type': 'rectangle', 'to_world': _transform(np.asarray(g['rot']), g['pos']) @ T.scale([2, 2, 1]),
                          'bsdf': {**bs, 'alpha': p['table_roughness'], 'diffuse_reflectance': {'type': 'rgb', 'value': p['table_linear_rgb']}}}
        print('plane', g['pos'], g['rot'])
    else:
        obj = {'type': 'cube', 'to_world': T.scale(g['size'])} if g['kind'] == 'box' else {
            'type': 'cylinder', 'p0': [0, 0, -g['size'][1]], 'p1': [0, 0, g['size'][1]], 'radius': g['size'][0]}
        scene[f"small_group_{g['id']}"] = {'type': 'shapegroup', 'object': {**obj, 'bsdf': bs}}
        scene[f"small{g['id']}"] = {'type': 'instance', 'group': {'type': 'ref', 'id': f"small_group_{g['id']}"}}
small = [g for g in meta['geoms'] if g['kind'] in ('box', 'cylinder')]
for link, items in links.items():
    scene[f'link_group_{link}'] = {'type': 'shapegroup', 'object': mesh('link', np.concatenate([v for v, _ in items]), np.concatenate([c for _, c in items]), plastic)}
    scene[f'link{link}'] = {'type': 'instance', 'group': {'type': 'ref', 'id': f'link_group_{link}'}}
far = np.zeros((LIMIT, 3, 3), np.float32)
far[:, 1, 0] = far[:, 2, 1] = 1e-3
far += [0, 0, -50]
scene['bodies'] = mesh('bodies', far, np.zeros((LIMIT, 3)), plastic)
for i in range(4):
    scene[f'rim{i}'] = {'type': 'cube', 'bsdf': {'type': 'roughplastic', 'alpha': .16, 'diffuse_reflectance': {'type': 'rgb', 'value': [.25, .23, .2]}}}
scene['sensor'] = _sensor(meta['wrist_fovy'], 320, 240)
sc = mi.load_dict(scene, optimize=False)
pars = mi.traverse(sc)
print([k for k in pars.keys() if 'bodies' in k or 'rim0' in k or 'link0' in k or 'reflectance' in k])
PKEY = next(k for k in pars.keys() if k.endswith('diffuse_reflectance.data'))
now = tick('scene once per process', now)
source = data / 'catalog/source'
archive = zipfile.ZipFile(source / 'complete.zip')
library = _Library(archive, source)
now = tick('ldraw index', now)
stock = lambda s, seed: mi.render(s, sensor=0, spp=1024, seed=seed)
frozen = dr.freeze(stock, limit=4)
state = {}


def bind(t):
    def geometry(x):
        try:
            return library.part(x['part_id'], x['frame'])
        except ValueError as error:
            print('prototype omits', error)
            return np.zeros((0, 3, 3)), np.zeros((0, 3))
    parts = [geometry(x) for x in t.parts]
    count = sum(len(v) for v, _ in parts)
    local, color = np.zeros((LIMIT, 3, 3), np.float32), np.zeros((LIMIT, 3), np.float32)
    body = np.full(LIMIT, len(parts), np.uint32)
    local[count:] = far[count:]
    color[:count] = np.concatenate([c for _, c in parts])
    local[:count] = np.concatenate([v for v, _ in parts])
    body[:count] = np.repeat(np.arange(len(parts)), [len(v) for v, _ in parts])
    state.update(local=mi.Point3f(local.reshape(-1, 3).T), body=mi.UInt32(np.repeat(body, 3)), t=t, count=count)
    pars['bodies.vertex_texcoords'] = uv(color).ravel()
    pars[PKEY] = mi.TensorXf(palette)
    assert len(used) <= PALETTE
    for i, rb in enumerate(t.static_boxes):
        cube = mi.traverse(mi.load_dict({'type': 'cube', 'to_world': _transform(Rotation.from_quat(np.roll(rb[2], -1)).as_matrix(), rb[0]) @ T.scale(rb[1])}))
        for f in ('vertex_positions', 'vertex_normals'):
            pars[f'rim{i}.{f}'] = cube[f]
    dr.eval(state['local'], state['body'])


def pose(f):
    t = state['t']
    b = t['body_poses_xyz_wxyz'][f]
    R = np.concatenate([Rotation.from_quat(np.roll(b[:, 3:], -1, axis=1)).as_matrix(), np.eye(3)[None]]).astype(np.float32)
    x = np.concatenate([b[:, :3], np.zeros((1, 3))]).astype(np.float32)
    m = mi.TensorXf(np.concatenate([R, x[:, :, None]], 2)).array
    j, v = state['body'] * 12, state['local']
    g = lambda k: dr.gather(mi.Float, m, j + k)
    world = mi.Point3f(*[dr.fma(g(4 * r), v.x, dr.fma(g(4 * r + 1), v.y, dr.fma(g(4 * r + 2), v.z, g(4 * r + 3)))) for r in range(3)])
    pars['bodies.vertex_positions'] = dr.ravel(world)
    a = t['arm_poses_xyz_wxyz'][f]
    L = Rotation.from_quat(np.roll(a[:, 3:], -1, axis=1)).as_matrix()
    for link in links:
        if link >= 0:
            pars[f'link{link}.to_world'] = _transform(L[link], a[link, :3])
    for g_ in small:
        k = g_['link']
        pars[f"small{g_['id']}.to_world"] = _transform(L[k] @ np.asarray(g_['rot']), a[k, :3] + L[k] @ g_['pos'])
    c = meta['camera']
    o, r = a[c['link'], :3] + L[c['link']] @ c['pos'], L[c['link']] @ np.asarray(c['rot'])
    pars['sensor.to_world'] = T.look_at(origin=o, target=o - r[:, 2], up=r[:, 1])
    pars.update()


import pickle
truth = {r['key']: r['rgb'] for r in pickle.load(open('/tmp/rs/base.pkl', 'rb'))}
for pile, key, offset in fixed_windows(view, 3, 2):
    began = time.monotonic()
    t = view.trajectory(view.report['segments'][key]['trajectory'])
    if state.get('t') is not t:
        bind(t)
    bound = time.monotonic()
    f = view.report['segments'][key]['range'][0] + offset
    pose(f)
    dr.eval(); dr.sync_thread()
    posed = time.monotonic()
    before = frozen.n_recordings
    pix = frozen(sc, dr.opaque(mi.UInt32, p['seed'] + f))
    image = np.array(mi.Bitmap(pix * p['exposure_gain']).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.UInt8, srgb_gamma=True))
    done = time.monotonic()
    e = image.astype(float) - truth[(key, offset)].astype(float)
    print(f"{pile[:6]} {t.command['phrase']:6} tris {state['count']:7} bind {bound - began:6.3f} pose {posed - bound:6.3f} rgb {done - posed:7.3f} recorded {frozen.n_recordings - before}"
          f" diff rms {np.sqrt((e ** 2).mean()):.2f} mean {e.mean():+.3f} max {abs(e).max():.0f}", flush=True)
for name, repeat in (('pose only', pose), ('pose + rgb', lambda i: (pose(i), np.array(frozen(sc, dr.opaque(mi.UInt32, i)))))):
    now = time.monotonic()
    for i in range(10, 30):
        repeat(i)
    dr.eval(); dr.sync_thread()
    print(name, 'ms per frame', round((time.monotonic() - now) * 50, 1))
