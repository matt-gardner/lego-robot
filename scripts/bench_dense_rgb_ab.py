"""CPU-only material-interning A/B, no disk pixels. Check actual renderer output on moving requests.

The next action selects how many recorded control advances to apply, based on a
fresh sensor readback. This tests the renderer boundary only, not RL or dynamics latency.
The candidate must reproduce images; report even a one-code difference and never silently accept.
"""
import argparse
import gc
import time
from pathlib import Path

import cv2
import drjit as dr
import mitsuba as mi
import numpy as np
from so101.control_model.dense_wrist import DenseWristScene
from bench_dense_wrist import digest, emit, measured


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('episode', type=Path)
    p.add_argument('--frame', type=int, default=50)
    p.add_argument('--count', type=int, default=2)
    p.add_argument('--pass-spp', type=int, default=32)
    p.add_argument('--order', choices=('AB','BA','AA','AAB'), default='AB')
    p.add_argument('--kernels', action='store_true', help='include DrJit JIT diagnostics; compare arms only under identical instrumentation')
    args = p.parse_args()
    assert args.pass_spp > 0 and 1024 % args.pass_spp == 0
    cv2.setNumThreads(1)
    mi.set_log_level(mi.LogLevel.Error)
    load0 = mi.load_dict
    def load(spec, *a, **kw):
        if spec.get('type') == 'scene':
            spec['integrator']['samples_per_pass'] = args.pass_spp
        return load0(spec, *a, **kw)
    mi.load_dict = load
    expected = {}
    exact = True
    for n, arm in enumerate(args.order):
        DenseWristScene.share_mesh_materials = arm == 'B'
        s, build = measured(DenseWristScene.open, args.episode, variant='llvm_ad_rgb')
        assert dr.thread_count() == 4 and s._profile['samples'] == 1024
        emit(arm=arm, build_s=build, spp=1024, pass_spp=args.pass_spp, episode=str(args.episode), unique_bsdfs=sum(k.endswith('bsdf.alpha.value') for k in s._pars.keys()))
        frame = args.frame
        for _ in range(args.count):
            t = time.perf_counter()
            _, update = measured(s._frame, frame)
            with dr.scoped_set_flag(dr.JitFlag.KernelHistory, args.kernels):
                img, trace_and_read = measured(s.render_wrist, frame)
            total = time.perf_counter() - t
            if args.kernels:
                h = dr.kernel_history()
                emit(kernel_count=len(h), execution_ms=sum(x['execution_time'] for x in h), codegen_ms=sum(x.get('codegen_time',0.) for x in h), backend_ms=sum(x.get('backend_time',0.) for x in h))
            assert img.shape == (240,320,3) and img.dtype == np.uint8
            if not n:
                expected[frame] = img
            diff = abs(img.astype(np.int16)-expected[frame])
            exact &= not diff.any()
            advance = 1 + (int(img[120,160,1]) >= 128)
            emit(arm=arm, frame=frame, advance=advance, update_s=update, trace_and_read_s=trace_and_read, total_s=total, sha=digest(img), pose_sha=[digest(s._bodies[frame]),digest(s._links[frame])], mismatch_channels=int(np.count_nonzero(diff)), max_code=int(diff.max()), mae=float(diff.mean()))
            frame += advance
        del s
        gc.collect()
        dr.sync_thread()
        dr.flush_malloc_cache()
    emit(exact=bool(exact))


if __name__ == '__main__':
    main()
