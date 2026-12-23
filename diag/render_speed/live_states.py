"""RL-style rendering: many new robot states of live piles, one image each. usage: DATA SAMPLES [WORKERS...]

States come from recorded motion with random joint-free perturbations of the
bodies, so no two images repeat and nothing depends on a recording's frame order.
Reports images per second with every state new, on one pile and when each worker
alternates between several live piles, plus current-state visibility labels.
"""
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np


def states(view, name, count, seed):
    t = view.trajectory(name)
    rng = np.random.default_rng(seed)
    f = rng.integers(0, t.num_observations if hasattr(t, 'num_observations') else len(t['time_s']), count)
    bodies = np.array(t['body_poses_xyz_wxyz'][f])
    bodies[..., :2] += rng.normal(0, 2e-4, bodies[..., :2].shape)  # Every body moves in every state.
    return t, bodies, np.array(t['arm_poses_xyz_wxyz'][f])


def work(data, samples, index, barrier, results, piles, count):
    from so101.sft_view import SftView, current
    from so101.wrist_renderer import WristRenderer
    view = SftView(data / 'sft/revisions' / current(data / 'sft'))
    names = {}
    for row in view.report['recordings'].values():
        if row['command'] in ('grasp', 'place', 'push'):
            names.setdefault(row['pile_sha256'], row['trajectory'])
    chosen = sorted(names.items())[index * 5:index * 5 + piles]
    r = WristRenderer(samples=samples)
    sets = [(pile, *states(view, name, count, index)) for pile, name in chosen]
    for pile, t, bodies, links in sets:
        for i in range(3):
            r.set_pile(pile, t.parts, t.static_boxes)
            r.pose(bodies[i], links[i])
            r.rgb(i)
            r.seen(bodies[[i]], links[[i]], t.command['target_index'])
    barrier.wait()
    began, parts = time.monotonic(), np.zeros(4)
    for i in range(count):
        pile, t, bodies, links = sets[i % piles]
        a = time.monotonic()
        r.set_pile(pile, t.parts, t.static_boxes)
        b = time.monotonic()
        r.pose(bodies[i], links[i])
        pixels = r.trace(1000 + i)
        c = time.monotonic()
        r.seen(bodies[[i]], links[[i]], t.command['target_index'])
        d = time.monotonic()
        r.image(pixels)
        parts += np.diff([a, b, c, d, time.monotonic()])
    results.put((time.monotonic() - began, parts / count * 1e3, r.trace_graph.n_recordings))


def main():
    data, samples = Path(sys.argv[1]), int(sys.argv[2])
    ctx = mp.get_context('spawn')
    for piles in (1, 4):
        for workers in map(int, sys.argv[3:] or ['1', '3']):
            barrier, results, count = ctx.Barrier(workers), ctx.Queue(), 200
            procs = [ctx.Process(target=work, args=(data, samples, i, barrier, results, piles, count)) for i in range(workers)]
            for p in procs:
                p.start()
            rows = [results.get(timeout=300) for _ in procs]
            for p in procs:
                p.join()
            print(f'samples {samples} workers {workers} live piles per worker {piles}: {workers * count / max(r[0] for r in rows):.1f} new states/s,'
                  f' ms switch/pose/label/wait {np.mean([r[1] for r in rows], 0).round(1)}, traces per worker {rows[0][2]}', flush=True)


if __name__ == '__main__':
    main()
