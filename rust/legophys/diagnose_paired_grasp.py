"""Fresh replay of the preserved paired primitive grasp; report failures, never relax gates.

All snapshots emitted here belong only to the recorded exact native hash. Foreign
snapshots are never read. Contact caches refer to pre-integration solves.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
from unittest.mock import patch

import mujoco as mj
import numpy as np
import legophys._native as native
from legophys import World, __version__


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def rotation(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def replay(fixture, robot, output, instrument=False):
    output.parent.mkdir(parents=True, exist_ok=True)
    files = [fixture/'drops.json', fixture/'model.xml', robot]
    result = dict(kind='preserved primitive paired-grasp fresh replay', package_version=__version__,
                  native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                  platform=f'{platform.system()} {platform.machine()} CPython {platform.python_version()}',
                  inputs={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                  instrument=instrument, snapshots='same exact native build only; no foreign snapshot input')
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        world = World.primitive_3001()
        for event in json.loads(files[0].read_text())['events']:
            tick = round(500*event['simulation_time_s'])
            world.step(tick-world.tick)
            world.add_event(json.dumps(event['placements']))
        assert len(world.poses()) == 100
        world.step(200)
        world.step(1300)
        world.start_pick(str(robot), accessible=True, paired=True)
        target = world.pick_state()[0]
        start = np.array(world.poses()[target-1])
        result.update(target=target, pick_start_tick=world.tick, dt=world.dt,
                      start_pose=start.tolist(), start_state_digest=digest((world.poses(), world.velocities(), world.joints())))
        if hasattr(world, 'body_mass_properties'):
            result['target_mass_properties'] = world.body_mass_properties()[target-1]
        output.with_suffix('.start.snapshot').write_bytes(world.save())
        trace = {key: [] for key in ('target_pose', 'target_velocity', 'arm_poses', 'joint_positions',
                                    'joint_velocities', 'jaw_loads', 'slip_m', 'relative_translation_m',
                                    'contact_counts', 'native_peak_m')}
        hashes, events = [], []
        hold = None
        max_slip = 0.
        first_over = None
        previous_counts = None
        for tick in range(5000):
            before_body = np.array(world.poses()[target-1])
            before_arm = np.array(world.arm_poses())
            relative = rotation(before_arm[4, 3:]).T @ (before_body[:3]-before_arm[4, :3])
            if tick >= 950:
                if hold is None:
                    hold = relative.copy()
                max_slip = max(max_slip, float(np.linalg.norm(relative-hold)))
            read_only_probe = instrument and tick in (0, 950, 1265, 1266, 1267, 4999)
            saved = world.save() if read_only_probe else None
            command = world.arm_command_diagnostic() if instrument else None
            if read_only_probe:
                assert world.save() == saved
            peak = world.audit_step() if instrument and 1200 <= tick <= 1300 else world.step(1)
            slip = world.pick_state()[1]
            assert abs(slip-max_slip) < 1e-12, (tick, slip, max_slip)
            if slip >= .0001 and first_over is None:
                first_over = tick
            contacts = [row for row in world.arm_contacts() if row[1] == target]
            counts = [sum(row[0] == link for row in contacts) for link in range(6)]
            loads = world.jaw_loads(target)
            poses, velocities = world.poses(), world.velocities()
            arms, joints = world.arm_poses(), world.joints()
            hashes.append(digest((poses, velocities, arms, joints, world.joint_velocities(),
                                  world.contacts(), world.arm_contacts(), loads, world.pick_state(), peak)))
            values = (poses[target-1], velocities[target-1], arms, joints, world.joint_velocities(),
                      loads, slip, relative.tolist(), counts, peak)
            for key, value in zip(trace, values, strict=True):
                trace[key].append(value)
            if (tick in (0, 599, 624, 899, 949, 950, 999, 1000, 1199, 1499, 1649, 2000, 2999, 3999, 4999)
                    or 1200 <= tick <= 1300
                    or tick == first_over or (tick >= 900 and counts != previous_counts)):
                event = dict(pick_step=tick, time_s=tick*world.dt, pre_body_pose=before_body.tolist(),
                             pre_arm_poses=before_arm.tolist(), post_slip_m=slip,
                             contacts=contacts, jaw_loads_n=loads, command=command)
                if instrument:
                    saved = world.save() if read_only_probe else None
                    event['cached_arm_geometry'] = [r for r in world.cached_arm_contact_geometry() if r['body_id'] == target]
                    if read_only_probe:
                        assert world.save() == saved
                events.append(event)
            previous_counts = counts
            if tick == 999:
                output.with_suffix('.mid.snapshot').write_bytes(world.save())
        lift = world.poses()[target-1][2]-start[2]
        slip = world.pick_state()[1]
        depth = world.arm_depth()
        result.update(ticks=5000, terminal_lift_m=lift, maximum_slip_m=slip,
                      independently_measured_slip_m=max_slip,
                      arm_peak_depth_m=depth, first_slip_gate_failure_pick_step=first_over,
                      gate=dict(min_lift_m=.060, max_slip_m=.0001, max_arm_depth_m=.00005),
                      passed=lift >= .060 and slip < .0001 and depth < .00005,
                      per_tick_public_state_digest=digest(hashes), per_tick_digests=hashes,
                      events=events, terminal_pose=world.poses()[target-1],
                      observer_read_only_probe_steps=[0, 950, 1265, 1266, 1267, 4999] if instrument else [],
                      scope='one preserved 100-body primitive benchmark, selected target; not general grasps or a source fix')
        np.savez_compressed(output.with_suffix('.npz'), **trace)
        output.with_suffix('.final.snapshot').write_bytes(world.save())
        output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k not in ('events', 'per_tick_digests')}))
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--robot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--instrument', action='store_true')
    args = parser.parse_args()
    replay(args.fixture, args.robot, args.output, args.instrument)
