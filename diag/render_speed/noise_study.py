"""Is the new renderer's image the stock image plus sampling noise, and what does each sample count cost?

usage: noise_study.py DATA BASE.pkl OUT_FOLDER

For chosen windows: a reference from the stock scene (16 x 1024 samples, its own
seeds), then stock and new at 1024 with fresh seeds, and new at fewer samples.
Errors are in final 8-bit sRGB units but unrounded, so rounding does not hide bias.
"""
from pathlib import Path
import pickle
import sys
import time

import cv2
import drjit as dr
import mitsuba as mi
import numpy as np

from so101.control_model.dense_wrist import DenseWristScene
from so101.live_dense_photo import _transform
from so101.sft_view import SftView, current
from so101.wrist_renderer import wrist_renderer

data, base, folder = (Path(a) for a in sys.argv[1:])
folder.mkdir(exist_ok=True)
view = SftView(data / 'sft/revisions' / current(data / 'sft'))
r = wrist_renderer()
gain = r.profile['exposure_gain']
SEEDS = 16


def srgb(linear):
    x = np.clip(linear * gain, 0, 1)
    return 255 * np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)


def shoot(program, scene, seed):
    began = time.monotonic()
    image = np.array(program(scene, dr.opaque(mi.UInt32, seed)))
    return image, time.monotonic() - began


def rms(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


cases = pickle.loads(base.read_bytes())
stock, held = None, None
programs = {}
for spp in (1024, 512, 256, 128):
    programs[spp] = dr.freeze(lambda scene, seed, spp=spp: mi.render(scene, sensor=0, spp=spp, seed=seed), limit=4)
print('window                    | stock vs ref | new vs ref | stock vs stock | new vs stock | bias new-ref, stock-ref | ref-to-ref | new error at 1024/512/256/128')
for case in cases[1::2]:
    key, offset = case['key']
    t = view.trajectory(view.report['segments'][key]['trajectory'])
    f = case['labels'][0]['source_frame']
    if held != t.doc['pile_sha256']:
        stock = DenseWristScene(t, variant='metal_ad_rgb')
        old_program = dr.freeze(lambda scene, seed: mi.render(scene, sensor=0, spp=1024, seed=seed), limit=4)
        held = t.doc['pile_sha256']
    stock.bind_trajectory(t)
    stock._frame(f)
    r.set_pile(held, t.parts, t.static_boxes)
    for i, (centre, half, rot) in enumerate(r.static_boxes):
        cube = mi.traverse(mi.load_dict({'type': 'cube', 'to_world': _transform(rot, centre) @ mi.ScalarTransform4f.scale(half)}))
        for field in ('vertex_positions', 'vertex_normals'):
            stock._pars[f'rim{i}.{field}'] = cube[field]
    stock._pars.update()
    r.pose(t['body_poses_xyz_wxyz'][f], t['arm_poses_xyz_wxyz'][f])
    olds = np.stack([shoot(old_program, stock._sc, 50_000 + 977 * k)[0] for k in range(SEEDS)])
    news = np.stack([shoot(programs[1024], r.scene, 90_000 + 977 * k)[0] for k in range(SEEDS)])
    ref, new_ref = srgb(olds.mean(0)), srgb(news.mean(0))
    a, b = srgb(shoot(old_program, stock._sc, 11)[0]), srgb(shoot(old_program, stock._sc, 12)[0])
    line, strip, times = [], [], []
    for spp, program in programs.items():
        for k in range(2):
            np.array(program(r.scene, dr.opaque(mi.UInt32, k)))
        began = time.monotonic()
        for k in range(6):
            image = np.array(program(r.scene, dr.opaque(mi.UInt32, 700 + k)))
        times.append((time.monotonic() - began) / 6)
        line.append(rms(srgb(image), ref))
        strip.append(srgb(image))
    c = strip[0]
    print(f"{key[:9]} {t.command['phrase']:6}{f:4} | {rms(a, ref):.3f} | {rms(c, ref):.3f} | {rms(a, b):.3f} | {rms(c, a):.3f} | {(new_ref - ref).mean():+.4f} | {rms(new_ref, ref):.3f} | "
          + ' '.join(f'{e:.2f}' for e in line) + ' | seconds ' + ' '.join(f'{s:.3f}' for s in times), flush=True)
    rows = [ref, *strip]
    cv2.imwrite(str(folder / f"{key[:9]}_{t.command['phrase']}_{f}.png"), np.hstack([np.clip(np.rint(x), 0, 255).astype(np.uint8) for x in rows])[..., ::-1])
