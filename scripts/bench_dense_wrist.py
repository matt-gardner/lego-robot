"""CPU-only, synchronized renderer benchmark; never enters a trainer or renders a future RGB label.

One serial scene. Hash in memory, discard pixels. JSONL stdout for progress on long CPU renders.
"""
import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path

import cv2
import drjit as dr
import mitsuba as mi
import numpy as np
import so101.control_model.dense_wrist as wrist


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def emit(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def measured(fn, *args, **kwargs):
    t = time.perf_counter()
    result = fn(*args, **kwargs)
    dr.sync_thread()
    return result, time.perf_counter() - t


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('episode', type=Path)
    p.add_argument('--frame', type=int, default=53)
    p.add_argument('--online', type=int, default=0, help='trace N sequentially requested action-dependent observations instead of a training window')
    p.add_argument('--pass-spp', type=int, default=0, help='for bounded CPU memory; changes RNG partition; must match on both arms')
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.pass_spp:
        assert 1024 % args.pass_spp == 0
        original = mi.load_dict
        def load(spec, *a, **kw):
            if spec.get('type') == 'scene':
                spec['integrator']['samples_per_pass'] = args.pass_spp
            return original(spec, *a, **kw)
        mi.load_dict = load
    emit(episode=str(args.episode), episode_sha=digest(np.fromfile(args.episode/'episode.npz', dtype=np.uint8)), mitsuba=mi.__version__, drjit=dr.__version__, cpus=sorted(os.sched_getaffinity(0)), pass_spp=args.pass_spp or 1024, mode='online' if args.online else 'supervised')
    s, build = measured(wrist.DenseWristScene.open, args.episode, variant='llvm_ad_rgb')
    assert s._profile['samples'] == 1024 and dr.thread_count() == 4
    emit(build_s=build, spp=1024, parts=len(s._bodies[0]), rig=len(s._rig['geoms']))
    masks = []
    original_box = wrist.oriented_box_from_mask
    def box(mask):
        masks.append((digest(mask), int(mask.sum())))
        return original_box(mask)
    wrist.oriented_box_from_mask = box
    def label(i):
        _, update = measured(s._frame, i)
        masks.clear()
        labels, rays = measured(s.wrist_labels, i)
        emit(kind='label', frame=i, update_s=update, rays_box_s=rays, masks=masks, labels=labels)
    def rgb(i):
        start = time.perf_counter()
        _, update = measured(s._frame, i)
        def trace():
            pix = mi.render(s._sc, sensor=0, spp=1024, seed=s._profile['seed']+i)
            dr.eval(pix)
            return pix
        pix, trace_s = measured(trace)
        def read():
            return np.array(mi.Bitmap(pix*s._profile['exposure_gain']).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.UInt8, srgb_gamma=True), copy=True)
        img, read_s = measured(read)
        total = time.perf_counter()-start
        assert img.shape == (240,320,3) and img.dtype == np.uint8
        sha = digest(img)
        emit(kind='rgb', frame=i, sha=sha, pose_sha=digest(s._bodies[i])+':'+digest(s._links[i]), update_s=update, trace_s=trace_s, read_s=read_s, total_s=total, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return img
    start = time.perf_counter()
    if args.online:
        # Branch into one of two recorded action outcomes using only a freshly read observation.
        # Replay stressor, not a closed-loop dynamics or policy benchmark.
        i = args.frame
        for _ in range(args.online):
            img = rgb(i)
            i += 1 + (int(img[120,160,1]) % 2)
    else:
        for i in range(args.frame, args.frame+51):
            label(i)
        for i in range(args.frame-3, args.frame+1):
            rgb(i)
    emit(window_s=time.perf_counter()-start, build_s=build)


if __name__ == '__main__':
    main()
