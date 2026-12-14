"""Independent high-precision LOCAL-operand camera/FK audit, never a renderer.

Uses compiled local body/joint/geom/camera attributes and the complete assigned
qpos only. It never uses MuJoCo FK outputs as reference operands, steps dynamics,
imports a teacher label helper or changes a production tolerance/gate. Compiled
model identity is shared; this does not independently validate the XML compiler.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pose:
    position: tuple
    quaternion: tuple  # Hamilton wxyz, local axes to world


class GeometryAudit:
    def __init__(self, digits=80):
        import mpmath
        if digits < 50:
            raise ValueError("Independent reference requires at least50 decimal digits")
        self.mp = mpmath.mp.clone()  # Never change global library precision.
        self.mp.dps = digits

    def numbers(self, values):
        result = tuple(self.mp.mpf(float(x)) for x in values)
        if not all(self.mp.isfinite(x) for x in result):
            raise ValueError("Nonfinite local geometry operand")
        return result

    def norm(self, values):
        return self.mp.sqrt(sum(x * x for x in values))

    def unit(self, values):
        length = self.norm(values)
        if not length:
            raise ValueError("Zero quaternion/axis")
        return tuple(x / length for x in values)

    def multiply(self, a, b):
        w, x, y, z = a
        s, u, v, t = b
        return (w*s-x*u-y*v-z*t, w*u+x*s+y*t-z*v,
                w*v-x*t+y*s+z*u, w*t+x*v-y*u+z*s)

    def rotate(self, quaternion, vector):
        q = quaternion
        return self.multiply(self.multiply(q, (self.mp.mpf(0),) + tuple(vector)),
                             (q[0], -q[1], -q[2], -q[3]))[1:]

    def point(self, pose, local):
        rotated = self.rotate(pose.quaternion, local)
        return tuple(a + b for a, b in zip(pose.position, rotated))

    def compose(self, parent, position, quaternion):
        return Pose(self.point(parent, position), self.unit(self.multiply(parent.quaternion, quaternion)))

    def matrix(self, pose):
        columns = [self.rotate(pose.quaternion, tuple(self.mp.mpf(i == j) for i in range(3))) for j in range(3)]
        return tuple(tuple(columns[j][i] for j in range(3)) for i in range(3))

    def relative_angle(self, expected, actual_wxyz):
        a, b = expected.quaternion, self.unit(self.numbers(actual_wxyz))
        relative = self.multiply((a[0], -a[1], -a[2], -a[3]), b)
        return 2 * self.mp.atan2(self.norm(relative[1:]), abs(relative[0]))

    def matrix_metrics(self, expected, actual_rows):
        actual = [self.numbers(row) for row in actual_rows]
        ref = self.matrix(expected)
        relative = [[sum(ref[k][i] * actual[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        sine = self.norm((relative[2][1]-relative[1][2], relative[0][2]-relative[2][0], relative[1][0]-relative[0][1])) / 2
        cosine = (sum(relative[i][i] for i in range(3)) - 1) / 2
        orthogonality = max(abs(sum(actual[k][i]*actual[k][j] for k in range(3)) - int(i == j)) for i in range(3) for j in range(3))
        return dict(rotation_angle_rad=float(self.mp.atan2(sine, cosine)),
                    rotation_entry_max_abs=float(max(abs(ref[i][j]-actual[i][j]) for i in range(3) for j in range(3))),
                    orthogonality_max_abs=float(orthogonality))

    def forward(self, model, qpos):
        # Fail closed on unsupported independently moving frames, rather than
        # silently borrowing their runtime world poses as reference operands.
        if int(model.nmocap) or any(int(v) != 0 for v in model.cam_mode):
            raise ValueError("Audit supports fixed attached cameras and no mocap bodies only")
        if len(qpos) != int(model.nq):
            raise ValueError("Complete assigned qpos required")
        qpos = self.numbers(qpos)
        zero, one = self.mp.mpf(0), self.mp.mpf(1)
        bodies = [Pose((zero, zero, zero), (one, zero, zero, zero))]
        for body in range(1, int(model.nbody)):
            parent = int(model.body_parentid[body])
            if not 0 <= parent < body:
                raise ValueError("Bodies must be in parent-first order")
            pose = self.compose(bodies[parent], self.numbers(model.body_pos[body]), self.unit(self.numbers(model.body_quat[body])))
            start, count = int(model.body_jntadr[body]), int(model.body_jntnum[body])
            for joint in range(start, start + count):
                kind, address = int(model.jnt_type[joint]), int(model.jnt_qposadr[joint])
                if kind == 0:  # Free joint qpos is a world pose, not a local delta.
                    if count != 1 or parent != 0:
                        raise ValueError("Free body must have one joint and world parent")
                    pose = Pose(qpos[address:address+3], self.unit(qpos[address+3:address+7]))
                    continue
                anchor_local = self.numbers(model.jnt_pos[joint])
                anchor_world = self.point(pose, anchor_local)
                if kind == 2:  # Slide along the current local joint axis.
                    axis_world = self.rotate(pose.quaternion, self.numbers(model.jnt_axis[joint]))
                    distance = qpos[address] - self.mp.mpf(float(model.qpos0[address]))
                    pose = Pose(tuple(x + distance*a for x, a in zip(pose.position, axis_world)), pose.quaternion)
                    continue
                if kind == 3:  # Hinge about its local anchor.
                    axis = self.unit(self.numbers(model.jnt_axis[joint]))
                    angle = qpos[address] - self.mp.mpf(float(model.qpos0[address]))
                    delta = (self.mp.cos(angle/2),) + tuple(self.mp.sin(angle/2)*a for a in axis)
                elif kind == 1:  # Ball, with the compiler's ordinary identity reference.
                    if tuple(float(v) for v in model.qpos0[address:address+4]) != (1., 0., 0., 0.):
                        raise ValueError("Nonidentity ball reference is not independently qualified")
                    delta = self.unit(qpos[address:address+4])
                else:
                    raise ValueError(f"Unsupported joint type{kind}")
                rotation = self.unit(self.multiply(pose.quaternion, delta))
                moved_anchor = self.rotate(rotation, anchor_local)
                pose = Pose(tuple(a-b for a, b in zip(anchor_world, moved_anchor)), rotation)
            bodies.append(pose)
        geoms = [self.compose(bodies[int(model.geom_bodyid[g])], self.numbers(model.geom_pos[g]), self.unit(self.numbers(model.geom_quat[g]))) for g in range(int(model.ngeom))]
        cameras = [self.compose(bodies[int(model.cam_bodyid[c])], self.numbers(model.cam_pos[c]), self.unit(self.numbers(model.cam_quat[c]))) for c in range(int(model.ncam))]
        return dict(bodies=bodies, geoms=geoms, cameras=cameras)

    def project(self, camera, world, *, fovy_deg, width=320, height=240):
        if width <= 0 or height <= 0 or not 0 < float(fovy_deg) < 180:
            raise ValueError("Invalid pinhole intrinsics")
        difference = tuple(a-b for a, b in zip(world, camera.position))
        q = camera.quaternion
        local = self.rotate((q[0], -q[1], -q[2], -q[3]), difference)
        depth = -local[2]  # OpenGL +X right,+Y up,-Z optical forward.
        if depth <= 0:
            raise ValueError("Point is not in front of camera")
        focal = self.mp.mpf(height) / (2 * self.mp.tan(self.mp.mpf(float(fovy_deg)) * self.mp.pi / 360))
        return (self.mp.mpf(width)/2 + focal*local[0]/depth,
                self.mp.mpf(height)/2 - focal*local[1]/depth, depth)
