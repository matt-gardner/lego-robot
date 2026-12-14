"""Extend a V3 capture without resetting its solver or contact history."""
import json
import sys
from pathlib import Path

import numpy as np
from legophys import World


def motion(p):
    distance = np.linalg.norm(p[:, :, :3]-p[0, :, :3], axis=2)*1000
    q = p[:, :, 3:]
    chord = np.minimum(np.linalg.norm(q-q[0], axis=2), np.linalg.norm(q+q[0], axis=2))
    return distance, 4*np.arcsin(chord/2)


def audit(folder):
    meta = json.loads((folder/'demo.json').read_text())
    assert meta['version'] == 3
    reference = np.load(folder/'poses.npz')['xyz_m_wxyz']
    events = {batch['tick']: batch['placements'] for batch in meta['spawns']}
    world = World.primitive_3001()
    poses, states, depths, supports = [], [], [], []
    for tick in range(12701):
        if tick in events:
            world.add_event(json.dumps([dict(position_m=item['xyz_m'], quaternion=item['wxyz'])
                                        for item in events[tick]]))
        p = world.poses()
        if tick < len(reference):
            np.testing.assert_array_equal(p, reference[tick, :len(p)])
        if tick >= 2700:
            poses.append(p)
            states.append(world.pile_motion())
            depths.append(world.fresh_depth_mm())
            supports.append(dict(world.support_impulses(96)))
        if tick < 12700:
            world.step(1)
    poses, states, depths = map(np.asarray, (poses, states, depths))
    assert states.shape == (10001, 100, 7)
    assert all(np.isfinite(x).all() for x in (poses, states, depths))
    v = states[1:, 95, 3:6]
    correction = np.diff(states[:, 95, :3], axis=0)-v/500
    print('start max_mm max_rad post_mm pair peak_J body96_mm speed_mm_s correction_path_mm support_weights')
    for i in range(0, 10000, 500):
        d, r = motion(poses[i:i+501])
        window = slice(i, i+500)
        z = depths[i+1:i+501]
        peak, a, b = z[z[:, 0].argmax()]
        loads = {}
        for row in supports[i+1:i+501]:
            for key, value in row.items():
                loads[key] = loads.get(key, 0)+value/9810
        print(5.4+i/500, *('%g' % x for x in (d.max(), r.max(), peak)), (int(a), int(b)),
              *('%g' % x for x in (states[i+1:i+501, :, 6].sum(1).max(), d[:, 95].max(),
                                   np.linalg.norm(v[window], axis=1).max(),
                                   np.linalg.norm(correction[window], axis=1).sum())),
              {k: round(x, 3) for k, x in loads.items() if abs(x) > .001})
    d, r = motion(poses[5000:])
    bound = d + 21*r
    tick, body = np.unravel_index(bound.argmax(), bound.shape)
    print('final 10s bound mm', bound.max(), 'body96', bound[:, 95].max())
    if not bound.max() < 0.1:
        raise ValueError(f'body {body+1} moved {bound.max()} mm (bound) at {15.4+tick/500:.3f}s')


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
