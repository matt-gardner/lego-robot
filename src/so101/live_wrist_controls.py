"""Deterministic analytic adversarial SENSOR controls, not collected trajectories.

These extra scenes never replace/reduce any real VIEW/GRASP/PLACE model. Dummy
hidden joints only exercise the same complete-qpos local-FK adapter. No native
simulation, teacher command/grade, TRAIN/VAL reassignment or admission is implied.
"""
from __future__ import annotations

import math


def controls():
    focal = 120/math.tan(math.radians(61.)/2)
    specifications = (
        ("near_clip_crossing", [0., 0., .08], .005, False, 401,
         {"center": None, "required_flag": "center:near_plane_uncertainty", "bbox": None}),
        ("opaque_occlusion", [0., 0., 0.], .01, True, 402,
         {"center": True, "visibility": "unresolved_without_actual_occlusion_or_segmentation_evidence", "primary_center_body": "occluder"}),
        ("target_image_boundary", [-160*.1/focal, 0., 0.], .005, False, 403,
         {"center": None, "required_flag": "center:image_boundary_uncertainty"}),
    )
    rows = []
    for name, position, half, occlusion, frame, expected in specifications:
        arm = ''.join(f'<body name="audit_arm_{i}" pos="0 0 -.01"><joint name="audit_joint_{i}"/>'
                      '<geom type="sphere" size=".002" group="3"/>' for i in range(6)) + '</body>'*6
        obstacle = ('<body name="occluder" pos="0 0 .05"><geom name="opaque_occluder" type="box" '
                    'size=".02 .02 .005" rgba=".05 .1 .8 1" group="0"/></body>') if occlusion else ''
        xyz = ' '.join(format(v, '.17g') for v in position)
        size = ' '.join([format(half, '.17g')]*3)
        xml = ('<mujoco model="explicit-analytic-sensor-'+name+'"><statistic extent="1"/>'
               '<visual><map znear=".02" zfar="1"/></visual><worldbody>'
               '<camera name="wrist_cam" pos="0 0 .1" fovy="61"/>'
               '<geom name="table" type="plane" size="1 1 .01"/>'+arm+
               f'<body name="target" pos="{xyz}"><freejoint/><geom name="actual_control_box" type="box" '
               f'size="{size}" rgba=".9 .18 .04 1" group="2"/></body>'+obstacle+'</worldbody></mujoco>')
        rows.append(dict(name=name, xml=xml, frame_index=frame, seed=1108+frame,
                         mapping=dict(joint_names=[f'audit_joint_{i}' for i in range(6)],
                                      link_names=[f'audit_arm_{i}' for i in range(6)], body_names=['target'], qpos_offsets=[6]),
                         state=dict(joint_positions_rad=[0.]*6, body_poses_xyz_wxyz=[position+[1., 0., 0., 0.]],
                                    tick=0, time_s=0.), expected=expected,
                         source_kind="synthetic analytic control, NOT a native trajectory or training example",
                         native_dynamics_used=False, admitted=False))
    return rows
