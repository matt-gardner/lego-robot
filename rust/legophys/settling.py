"""Extend a V3 capture without resetting its solver or contact history."""
import argparse
import hashlib
import json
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


def audit_settlement(folder, report_path=None, capture=None):
    """Replay V3 placements; report both distinct criteria without changing dynamics."""
    meta_path = folder / 'demo.json'
    meta = json.loads(meta_path.read_text())
    assert meta['version'] == 3
    reference_path = folder / 'poses.npz'
    reference = np.load(reference_path)['xyz_m_wxyz'] if reference_path.exists() else None
    events = {batch['tick']: batch['placements'] for batch in meta['spawns']}
    world = World.primitive_3001()
    shadow = World.primitive_3001()  # Detector off: same-build physical control.
    results = {}
    captured_ticks, captured_poses, captured_motion = [], [], []
    for tick in range(12701):
        if tick in events:
            batch = json.dumps([dict(position_m=item['xyz_m'], quaternion=item['wxyz'])
                                for item in events[tick]])
            world.add_event(batch)
            shadow.add_event(batch)
        np.testing.assert_array_equal(world.poses(), shadow.poses())
        np.testing.assert_array_equal(world.velocities(), shadow.velocities())
        if reference is not None and tick < len(reference):
            np.testing.assert_array_equal(world.poses(), reference[tick, :len(world.poses())])
        if capture and (2700 <= tick <= 4500 or 7700 <= tick <= 12700):
            captured_ticks.append(tick)
            captured_poses.append(world.poses())
            captured_motion.append(world.pile_motion())
        if capture and tick in (2700, 7700, 12700):
            capture.with_suffix(f'.tick-{tick}.snapshot').write_bytes(world.save())
        if tick == 2700:
            world.configure_settlement(3.6, 0.0001)  # Exactly the scheduled 5.4–9s hold.
        if tick == 4500:
            early = world.settlement()
            assert early['start_tick'] == 2700 and early['end_tick'] == 4500
            assert early['complete'] and early['finite'] and early['body_count'] == 100
            assert not early['settled'] and early['status'] == 'motion_exceeded', early
            results['early_hold'] = early
            results['early_envelope'] = world.settlement(criterion='envelope')
            world.configure_settlement(10., 0.0001)  # Same limit; last 10s at 25.4s.
        if tick == 12700:
            late = world.settlement()
            assert late['start_tick'] == 7700 and late['end_tick'] == 12700
            assert late['complete'] and late['finite'] and late['body_count'] == 100
            results['late_hold'] = late
            results['late_envelope'] = world.settlement(criterion='envelope')
        else:
            world.step(1)
            shadow.step(1)
    results.update(metric='sum_tick_translation_m + collision_radius_m * sum_tick_rotation_rad',
                   tape_sha256=hashlib.sha256(meta_path.read_bytes()).hexdigest(),
                   reference_samples_verified=len(reference) if reference is not None else 0,
                   same_build_detector_off_ticks_verified=12701, dt=world.dt)
    if capture:
        np.savez_compressed(capture, tick=np.asarray(captured_ticks),
                            xyz_m_wxyz=np.asarray(captured_poses),
                            com_mm_velocity_mm_s_energy_j=np.asarray(captured_motion))
    if report_path:
        report_path.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    for name in ('early_hold', 'late_hold', 'early_envelope', 'late_envelope'):
        report = results[name]
        worst = report['bodies'][report['worst_index']]
        print(json.dumps(dict(window=name, status=report['status'],
                              start_s=report['start_tick'] * world.dt,
                              end_s=report['end_tick'] * world.dt,
                              observed_ticks=report['observed_ticks'], body_count=report['body_count'],
                              worst=worst, threshold_m=report['max_motion_m']), allow_nan=False))
    if results['early_envelope']['settled'] or not results['late_envelope']['settled']:
        raise ValueError('Expected early envelope FAIL / late envelope PASS was not observed; no thresholds changed')
    print('Envelope early FAIL / late PASS at unchanged 0.1mm; cumulative path statuses above remain independent. '
          'Detector off/on poses and signed body velocities matched at all 12701 ticks on this build. '
          f'Historical reference samples compared: {results["reference_samples_verified"]}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--motion-only', action='store_true', help='native cumulative-path detector audit')
    parser.add_argument('--report', type=Path, help='write full native per-body diagnostics JSON')
    parser.add_argument('--capture', type=Path, help='save raw early/late tick states and endpoint snapshots')
    args = parser.parse_args()
    if args.motion_only:
        audit_settlement(args.folder, args.report, args.capture)
    else:
        audit(args.folder)
