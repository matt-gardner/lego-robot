"""Preserve a two-ring failure and audit last-solver patch coverage at pre-step poses."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import legophys._native as native
from check_annular import ring, pair, rotation


def audit(output, ticks=1500, capture=None):
    m = ring()
    world = pair(m, m, xyz=(0, 0, .005), second_xyz=(0, 0, .017))
    world.configure_settlement(.5)
    pose_trace, velocity_trace, count_trace, tilt_trace, energy_trace = [], [], [], [], []
    events = []
    prior_count = None
    max_depth = 0.
    first_contact = None
    count_histogram = Counter()
    mass = m['inertial']['mass_kg']
    inertia = np.array(m['inertial']['diagonal_kg_m2'])
    for _ in range(ticks):
        before = np.array(world.poses())
        peak = world.step(1)
        max_depth = max(max_depth, peak)
        after = np.array(world.poses())
        velocities = np.array(world.velocities())
        axes = [rotation(p[3:], [0, 0, 1]) for p in before]
        tilt = float(np.arctan2(np.linalg.norm(np.cross(*axes)), abs(np.dot(*axes))))
        details = world.cached_pile_contact_geometry() if hasattr(world, 'cached_pile_contact_geometry') else []
        inter = [row for row in details if row['pair'] == [1, 2]]
        active = [row for row in inter if row['solver_eligible']]
        count = len(active) if details else -1
        if inter and first_contact is None:
            first_contact = world.tick
        if first_contact is not None:
            count_histogram[count] += 1
        if inter and (count != prior_count or (first_contact is not None and world.tick < first_contact+5)):
            # Local witnesses require the saved PRE-step body frames. The native
            # cache and these impulses are not current terminal geometry.
            events.append(dict(tick=world.tick, before_poses=before.tolist(), tilt_rad=tilt,
                               solver_peak_m=peak, active_contact_count=count, rows=inter))
        prior_count = count
        energy = 0.
        for p, velocity in zip(after, velocities, strict=True):
            body_rate = rotation([p[3], *(-p[4:])], velocity[3:])
            energy += .5*mass*float(np.dot(velocity[:3], velocity[:3]))
            energy += .5*float(np.dot(body_rate*inertia, body_rate)) + mass*9.81*p[2]
        pose_trace.append(after)
        velocity_trace.append(velocities)
        count_trace.append(count)
        tilt_trace.append(tilt)
        energy_trace.append(energy)
    report = world.settlement(criterion='envelope')
    result = dict(kind='two analytic annuli stack diagnostic; failures preserved',
                  native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                  manifest=m, initial_origins_m=[[0, 0, .005], [0, 0, .017]],
                  ticks=ticks, dt=world.dt, peak_solve_depth_m=max_depth,
                  first_inter_ring_contact_tick=first_contact,
                  active_inter_ring_row_histogram=dict(count_histogram),
                  final_poses=world.poses(), final_velocities=world.velocities(),
                  terminal_contacts=world.current_contacts_with_methods(), settlement=report,
                  last_solver_geometry_api_available=hasattr(world, 'cached_pile_contact_geometry'),
                  patch_events=events,
                  scope='synthetic same-build fresh replay; no damping/tolerance change, no old snapshot migration or qualified stack/grasp claim')
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    if capture:
        np.savez_compressed(capture, poses=pose_trace, velocities=velocity_trace,
                            active_inter_ring_rows=count_trace, tilt_rad=tilt_trace, mechanical_energy_j=energy_trace)
        capture.with_suffix('.snapshot').write_bytes(world.save())
    print(json.dumps({k:v for k,v in result.items() if k not in ('manifest', 'patch_events', 'settlement')}))
    print(json.dumps(dict(path_status=report['path_status'], envelope_status=report['envelope_status'],
                          worst_path_m=report['worst_path_m'], worst_envelope_m=report['worst_envelope_m'],
                          patch_events=len(events))))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--ticks', type=int, default=1500)
    args = parser.parse_args()
    audit(args.output, args.ticks, args.capture)
