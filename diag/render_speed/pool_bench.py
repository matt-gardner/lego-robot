"""Windows per second from render worker processes alone, by worker count. usage: DATA SAMPLES SAMPLER SLOTS..."""
from collections import defaultdict
from pathlib import Path
import sys
import time

import numpy as np

from so101.control_model.dense_render_pool import DenseRenderPool
from so101.control_model.rolling_resident import RollingResident, Snapshot
sys.path.insert(0, str(Path(__file__).parent))
from owner_bench import request


def main():
    data, samples, sampler = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    snapshot = Snapshot(data / 'sft')
    queue = RollingResident(snapshot)
    piles = defaultdict(list)
    for k in queue.expected:
        piles[snapshot.data[k][0]].append(k)
    queue.close()
    order = np.random.default_rng(0).permutation(sorted(piles))
    for slots in map(int, sys.argv[4:]):
        lanes = [[k for p in order[i::slots] for k in piles[p]] for i in range(slots)]
        with DenseRenderPool(slots, catalog=snapshot.root, renderer=dict(samples=samples, sampler=sampler)) as pool:
            began, token, done, first, parts = time.monotonic(), 0, 0, None, []
            at = [0] * slots
            total = 64 + 256
            while done < total:
                for s in range(slots):
                    if pool.pending[s] is not None and pool.poll_ready(s):
                        t = pool.result(s, pool.pending[s])['telemetry']
                        done += 1
                        if done > 64:
                            parts.append((t['bind_seconds'], t['rgb_begin'] - t['label_begin'], t['rgb_end'] - t['rgb_begin'], t['end'] - t['begin']))
                        if done == 1:
                            first = time.monotonic() - began
                        if done == 64:
                            warm = time.monotonic()
                    if pool.pending[s] is None:
                        pile, _, key, offset, _ = snapshot.data[lanes[s][at[s]]]
                        at[s] += 1
                        token += 1
                        q = dict(request(snapshot.view, pile, key, offset), audit_masks=False)
                        pool.submit(s, token, q)
                time.sleep(.0005)
            rate = (total - 64) / (time.monotonic() - warm)
            print(f"{sampler} {samples} workers {slots}: first {first:.1f}s, first 64 {warm - began:.1f}s, steady {rate:.1f} windows/s = {32 / rate:.2f} s per 32;"
                  f" mean bind/label/rgb/total {np.mean(parts, 0).round(3)} peak {pool.watch.data['peak_workers_bytes'] / 2**30:.1f} GiB", flush=True)


if __name__ == '__main__':
    main()
