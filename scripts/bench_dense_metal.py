"""Matched native Metal wrist-only renderer benchmark. Never runs a trainer or falls back to CPU.

Run at a coordinated idle GPU boundary. Both arms build a fresh serial scene and render
all requested pixels. In-memory references are for comparison only; never supplied to a scene.
A=corrected trainer path, B=first-hit-only labels on the exact same RGB/material source. AA measures
stock repeatability; use BA in a separate process to counterbalance initialization effects.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import drjit as dr
import mitsuba as mi
import numpy as np
import psutil
import so101.control_model.dense_wrist as wrist
from so101.live_dense_photo import PROFILES


def emit(**fields):
    print(json.dumps(fields, allow_nan=False, sort_keys=True), flush=True)


def sha_bytes(x):
    return hashlib.sha256(x).hexdigest()


def sha_file(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def memory():
    # ru_maxrss on Darwin is bytes; RSS is process-wide, not GPU-only memory.
    result = dict(process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  process_rss_bytes=psutil.Process().memory_info().rss,
                  available_bytes=psutil.virtual_memory().available)
    if hasattr(dr.detail, 'malloc_watermark') and hasattr(dr.JitBackend, 'Metal'):
        result['drjit_metal_watermark_bytes'] = dr.detail.malloc_watermark(dr.JitBackend.Metal)
    return result


def headroom():
    m = memory()
    if m['available_bytes'] < 12*2**30 or m['process_rss_bytes'] > 52*2**30:
        raise MemoryError(m)


def timed(fn, *args, **kwargs):
    t = time.perf_counter()
    value = fn(*args, **kwargs)
    dr.sync_thread()
    return value, time.perf_counter()-t


def geometry_digest(scene):
    # Checks all realized mesh vertex positions and face bindings, not the hash
    # of an input archive. Done AFTER the timed measurements, once per arm.
    keys = sorted(k for k in scene._pars.keys() if k.endswith(('.vertex_positions','.faces')))
    if not keys:
        raise ValueError('no realized mesh parameters found')
    h = hashlib.sha256()
    for key in keys:
        a = np.asarray(scene._pars[key])
        h.update(json.dumps([key, a.shape, a.dtype.str]).encode())
        h.update(a.tobytes())
    return [len(keys), h.hexdigest()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('episode', type=Path)
    p.add_argument('--mode', choices=('online','sft','labels'), required=True)
    p.add_argument('--frame', type=int, default=53, help='last history frame; online starts at frame-3')
    p.add_argument('--order', choices=('A','B','AA','AB','BA','AAB'), default='AB')
    p.add_argument('--online-count', type=int, default=3)
    p.add_argument('--require-occluded-destination', action='store_true',
                   help='require at least one partially occluded disk with both surviving and blocked pixels')
    args = p.parse_args()
    if platform.system() != 'Darwin' or 'metal_ad_rgb' not in mi.variants():
        raise RuntimeError('requires native Darwin Mitsuba Metal; no fallback')
    if mi.__version__ != '3.9.1' or args.online_count < 1:
        raise ValueError('unsupported version/count')
    mi.set_variant('metal_ad_rgb')
    mi.set_log_level(mi.LogLevel.Error)
    profile = json.loads((PROFILES/'pile_pathtrace_v1.json').read_text())
    assert (profile['samples'], profile['seed'], profile['max_depth']) == (1024,1108,12)
    emit(mode=args.mode, order=args.order, episode=str(args.episode), episode_sha=sha_file(args.episode/'episode.npz'),
         profile_sha=sha_file(PROFILES/'pile_pathtrace_v1.json'), rig_sha=sha_file(PROFILES/'dense_arm_visual_v1.npz'),
         git_sha=subprocess.check_output(['git','rev-parse','HEAD'], cwd=PROFILES, text=True).strip(),
         system=platform.platform(), mitsuba=mi.__version__, drjit=dr.__version__, variant=mi.variant(),
         image_wh=[320,240], samples=1024, pass_spp=256, memory=memory())
    load0, render0, box0 = mi.load_dict, mi.render, wrist.oriented_box_from_mask
    def load(spec, *a, **kw):
        if spec.get('type') == 'scene':
            integ = spec['integrator']
            assert (integ['type'],integ['samples_per_pass'],integ['max_depth'],integ['rr_depth']) == ('path',256,12,5)
        return load0(spec, *a, **kw)
    mi.load_dict = load
    trace = []
    def render(*a, **kw):
        assert kw['spp'] == 1024 and kw['sensor'] == 0
        t = time.perf_counter()
        value = render0(*a, **kw)
        dr.eval(value)
        dr.sync_thread()
        trace.append(time.perf_counter()-t)
        return value
    mi.render = render
    masks, projected = [], []
    disk0 = wrist.projected_disk_mask
    def disk(*a, **kw):
        mask = disk0(*a, **kw)
        projected.append((sha_bytes(mask.tobytes()), int(mask.sum())))
        return mask
    wrist.projected_disk_mask = disk
    def box(mask):
        masks.append((sha_bytes(mask.tobytes()), int(mask.sum())))
        return box0(mask)
    wrist.oriented_box_from_mask = box
    images, states, labels = {}, {}, {}
    geom_ref = None
    all_exact = True
    for rep, arm in enumerate(args.order):
        headroom()
        wrist.DenseWristScene.first_hit_labels = arm == 'B'
        occluded_frames = []
        scene, build = timed(wrist.DenseWristScene.open, args.episode, variant='metal_ad_rgb')
        assert mi.variant() == 'metal_ad_rgb' and len(scene._sc.sensors()) == 1
        emit(rep=rep, arm=arm, build_s=build, parts=len(scene._bodies[0]), rig=len(scene._rig['geoms']), memory=memory())
        first = args.frame-3
        last = first + 2*(args.online_count-1) if args.mode=='online' else args.frame+50
        if not (0 <= first <= last < scene.num_observations):
            raise IndexError('frame range outside recording')
        start = time.perf_counter()
        measured_stages = 0.
        if args.mode != 'online':
            for i in range(args.frame, args.frame+51):
                headroom()
                _, upd = timed(scene._frame, i)
                masks.clear()
                projected.clear()
                vals, query = timed(scene.wrist_labels, i)
                measured_stages += upd+query
                blocked = None
                if projected:
                    idx = vals['command_roles'].index('destination')
                    blocked = projected[0][1] - masks[idx][1]
                    assert blocked >= 0
                    if blocked > 0 and masks[idx][1] > 0:
                        occluded_frames.append(i)
                expected = (list(masks), list(projected), vals)
                labels.setdefault(i, expected)
                exact = expected == labels[i]
                all_exact &= exact
                emit(rep=rep, arm=arm, frame=i, kind='label', update_s=upd, ray_box_s=query,
                     masks=masks, projected_disk=projected, blocked_disk_pixels=blocked, labels=vals, exact=exact)
        i = first
        for _ in range(0 if args.mode=='labels' else (4 if args.mode=='sft' else args.online_count)):
            headroom()
            t = time.perf_counter()
            _, upd = timed(scene._frame, i)
            trace.clear()
            img, render_s = timed(scene.render_wrist, i)
            e2e = time.perf_counter()-t
            assert len(trace) == 1 and img.shape == (240,320,3) and img.dtype == np.uint8
            measured_stages += e2e
            # Online consumer chooses the duration of the next recorded control
            # advance using ONLY this readback. Renderer latency, not physics/policy.
            advance = 1 + (int(img[120,160,1]) >= 128) if args.mode=='online' else 1
            pose = [sha_bytes(scene._bodies[i].tobytes()), sha_bytes(scene._links[i].tobytes())]
            if rep and i not in images:
                raise ValueError('diverged causal pose sequence')
            images.setdefault(i,img)
            states.setdefault(i,pose)
            diff = abs(img.astype(np.int16)-images[i])
            exact = bool((not diff.any()) and states[i] == pose)
            all_exact &= exact
            emit(rep=rep, arm=arm, kind='rgb', frame=i, pose=pose, sha=sha_bytes(img.tobytes()), advance=advance,
                 update_s=upd, trace_film_s=trace[0], readback_conversion_remainder_s=render_s-trace[0],
                 frame_e2e_s=e2e, exact=exact, different_channels=int(np.count_nonzero(diff)),
                 max_code=int(diff.max()), mae=float(diff.mean()), memory=memory())
            i += advance
        wall = time.perf_counter()-start
        if args.require_occluded_destination and not occluded_frames:
            raise ValueError('no partially occluded visible destination in requested horizon')
        emit(arm=arm, rep=rep, partially_occluded_destination_frames=occluded_frames)
        geom = geometry_digest(scene)
        if geom_ref is None:
            geom_ref = geom
        all_exact &= geom_ref == geom
        emit(rep=rep, arm=arm, mode=args.mode, measured_stage_sum_s=measured_stages,
             instrumented_window_wall_s=wall, window_including_build_s=wall+build,
             mesh_digest=geom, mesh_exact=geom_ref==geom, memory=memory())
        del scene
        gc.collect()
        dr.sync_thread()
        dr.flush_malloc_cache()
    emit(comparison_complete=True, all_exact=bool(all_exact) if len(args.order)>1 else None)
    if not all_exact:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
