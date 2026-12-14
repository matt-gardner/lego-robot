"""Recover portable original target52 physical initial conditions, never snapshots.

Run only with the pinned diagnostic04 native. Proves the complete original failed
trajectory against its preserved per-tick public digests before publishing the
numeric fixture. Warm contact caches are deliberately NOT exported: a consumer
starts cold and must report that distinction, not claim original continuation.
"""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
import legophys._native as native
from legophys import World

ORIGINAL = 'ab3b145f69c9fd8806b05b5777126ee91a0875fdb42347ef11791a94ee0e1c40'


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def capture(folder, robot, baseline_path, output):
    native_sha = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    assert native_sha == ORIGINAL, native_sha
    baseline = json.loads(baseline_path.read_text())
    with patch.object(mujoco, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        w = World.primitive_3001()
        for event in json.loads((folder/'drops.json').read_text())['events']:
            w.step(round(500*event['simulation_time_s'])-w.tick)
            w.add_event(json.dumps(event['placements']))
        w.step(1500)
        w.start_pick(str(robot), accessible=True, paired=True)
        assert (w.tick, w.pick_state()[0]) == (2700, 52)
        initial = dict(poses_m_wxyz=w.poses(), velocities_m_s_rad_s=w.velocities(),
                       joint_positions_rad=w.joints(), joint_velocities_rad_s=w.joint_velocities(),
                       arm_poses_m_wxyz=w.arm_poses(), tick=w.tick, dt_s=w.dt, target=52)
        assert digest((w.poses(), w.velocities(), w.joints())) == baseline['start_state_digest']
        commands = []
        for step in range(5000):
            if step in (0, 599, 624, 899, 949, 950, 999, 1000, 1199, 1265, 1266, 1267, 1499, 1649, 4999):
                commands.append(dict(pick_step=step, goal_control_bias_motor=w.arm_command_diagnostic()))
            peak = w.step(1)
            h = digest((w.poses(), w.velocities(), w.arm_poses(), w.joints(), w.joint_velocities(),
                        w.contacts(), w.arm_contacts(), w.jaw_loads(52), w.pick_state(), peak))
            assert h == baseline['per_tick_digests'][step], step
        assert w.pick_state()[1] == baseline['maximum_slip_m'] >= .0001
    result = dict(schema='legophys-target52-cold-initial-v1', initial=initial,
                  controller='unchanged native paired benchmark height/IK/bias-compensated PD',
                  paired=True, accessible=True, original=False, pick_ticks=5000,
                  sampled_original_commands=commands, original_native_sha256=native_sha,
                  original_public_digest=baseline['per_tick_public_state_digest'],
                  original_maximum_slip_m=w.pick_state()[1], verified_original_ticks=5000,
                  initial_contact_caches='empty; original warm caches intentionally not portable',
                  foreign_snapshot_input=False, mj_step_forbidden=True,
                  inputs={str(p.name): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (folder/'drops.json', folder/'model.xml', robot)},
                  gate=baseline['gate'])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('initial', 'sampled_original_commands')}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fixture', type=Path, required=True)
    p.add_argument('--robot', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    capture(a.fixture, a.robot, a.baseline, a.output)
