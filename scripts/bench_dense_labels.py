"""CPU equivalence check for first-hit entity labels; render no RGB or cached labels.

Alternate two independent fresh scene builds, deterministic pose sequence, fixed CPU affinity.
Report every transformed pose, oriented box, occlusion mask digest and per-stage wall time.
"""
import argparse
import gc
import os
import time
from pathlib import Path

import cv2
import drjit as dr
import numpy as np
import so101.control_model.dense_wrist as wrist
from bench_dense_wrist import digest, emit, measured


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('episode', type=Path)
    p.add_argument('--frame', type=int, required=True)
    p.add_argument('--count', type=int, default=51)
    p.add_argument('--order', choices=('AB','BA'), default='AB')
    args = p.parse_args()
    cv2.setNumThreads(1)
    masks = []
    original = wrist.oriented_box_from_mask
    def capture(mask):
        masks.append((digest(mask), int(mask.sum())))
        return original(mask)
    wrist.oriented_box_from_mask = capture
    expected = {}
    for arm in args.order:
        wrist.DenseWristScene.share_mesh_materials = arm == 'B'
        wrist.DenseWristScene.first_hit_labels = arm == 'B'
        s, build = measured(wrist.DenseWristScene.open, args.episode, variant='llvm_ad_rgb')
        assert dr.thread_count() == 4
        emit(arm=arm, episode=str(args.episode), cpus=sorted(os.sched_getaffinity(0)), build_s=build)
        start = time.perf_counter()
        for i in range(args.frame, args.frame + args.count):
            _, update = measured(s._frame, i)
            masks.clear()
            labels, rays = measured(s.wrist_labels, i)
            item = (list(masks), labels)
            if i in expected and item != expected[i]:
                raise AssertionError((i, item, expected[i]))
            expected[i] = item
            emit(kind='label', arm=arm, frame=i, update_s=update, rays_box_s=rays, masks=masks, labels=labels)
        emit(arm=arm, window_s=time.perf_counter()-start)
        del s
        gc.collect()
        dr.sync_thread()
        dr.flush_malloc_cache()
    emit(exact_frames=len(expected), passed=True)


if __name__ == '__main__':
    main()
