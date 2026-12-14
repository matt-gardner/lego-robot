"""Independent SI reductions for observational impulse-ledger regressions."""
import hashlib
import json

import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def physical(w):
    return dict(tick=w.tick, time_s=w.time, body_poses_xyz_wxyz=w.poses(),
        body_velocities_m_s_rad_s=w.velocities(), joint_positions_rad=w.joints(),
        joint_velocities_rad_s=w.joint_velocities(), arm_poses_xyz_wxyz=w.arm_poses(),
        arm_velocities_m_s_rad_s=w.arm_velocities())


def rotation(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def net(ledger, body):
    impulse, moment = np.zeros(3), np.zeros(3)
    for row in ledger['pairs']:
        if row['b']['body_id'] == body:
            impulse += row['impulse_on_b_world_ns']
            moment += row['moment_on_b_about_reference_world_nms']
        if row['a']['body_id'] == body:
            impulse -= row['impulse_on_b_world_ns']
            moment += row['moment_on_a_about_reference_world_nms']
    return impulse, moment


def balance(before, after, props, body, dt, ledger):
    j, moment = net(ledger, body)
    pose0, pose1 = [np.asarray(v['body_poses_xyz_wxyz'][body-1]) for v in (before, after)]
    v0, v1 = [np.asarray(v['body_velocities_m_s_rad_s'][body-1]) for v in (before, after)]
    r0, r1 = rotation(pose0[3:]), rotation(pose1[3:])
    local = np.asarray(props['tensor_kg_m2'])
    i0, i1 = r0@local@r0.T, r1@local@r1.T
    gravity = np.array([0., 0., -9.81])*props['mass_kg']*dt
    result = dict(linear_unexplained_ns=props['mass_kg']*(v1[:3]-v0[:3])-gravity-j,
                  frozen_inertia_angular_unexplained_nms=i0@(v1[3:]-v0[3:])-moment,
                  physical_angular_unexplained_nms=i1@v1[3:]-i0@v0[3:]-moment,
                  orientation_transport_nms=(i1-i0)@v1[3:], gravity_ns=gravity)
    return {k:v.tolist() for k,v in result.items()}
