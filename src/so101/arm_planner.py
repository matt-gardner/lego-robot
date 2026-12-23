"""Scripted SO-101 motion planning on a settled pile, in the robot frame (base axis at the origin).

Planning only reads geometry: it needs a robot model for kinematics, never a
simulated pile. ``plan`` returns joint waypoints for one command or raises
``NoPlan``. The recorder executes the plan and decides whether it worked.
"""
from dataclasses import dataclass, field
from functools import lru_cache
import json
import math

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, QhullError, cKDTree

TABLE_Z = -0.003
CLOSED = -0.17453
OPEN_FRACTION = 0.3  # Wider openings sweep the hinged jaw through neighbouring pieces.
REACH = (0.15, 0.26)
AZIMUTH = math.radians(75)
MARGIN = 0.001  # Added to every arm shape in clearance tests.
PAD_BELOW, PAD_ABOVE = 0.0084, 0.0021  # Fixed-jaw pad extent about the grasp site.
JAW_CLEARANCE = 0.0035  # Pad to piece while descending; covers static-friction position error.
MAX_GRASP_WIDTH = 0.018
FINGER_HALF_WIDTH = 0.005
MAX_SIDE_SLOPE = math.tan(math.radians(15))  # Steeper leans squeeze a piece out of the vertical jaws.
VIEW_PIXELS = 3072  # Visible target pixels required in a 640x480 wrist frame.


class NoPlan(ValueError):
    """This piece, placement and command have no acceptable motion."""


def rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def place_poses(poses, yaw, offset):
    """Rigidly turn poses about the vertical axis, then shift them; the pile itself is unchanged."""
    c, s = math.cos(yaw), math.sin(yaw)
    w, z = math.cos(yaw / 2), math.sin(yaw / 2)
    poses = np.asarray(poses, float)
    result = poses.copy()
    result[:, 0] = c * poses[:, 0] - s * poses[:, 1] + offset[0]
    result[:, 1] = s * poses[:, 0] + c * poses[:, 1] + offset[1]
    a, b, d, e = poses[:, 3:].T
    result[:, 3:] = np.c_[w * a - z * e, w * b - z * d, w * d + z * b, w * e + z * a]
    result[:, 3:] /= np.linalg.norm(result[:, 3:], axis=1)[:, None]
    return result


@lru_cache(maxsize=4096)
def surface_points(raw, spacing=0.002):
    """Local points covering every collision shape of one catalog part."""
    points = []
    for shape in json.loads(raw)['shapes']:
        kind, turn = shape['kind'], rotation(shape['pose']['quat'])
        if kind == 'box':
            half = np.asarray(shape['half_extents_m'], float)
            axes = [np.linspace(-h, h, max(2, int(2 * h / spacing) + 1)) for h in half]
            local = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
            local = local[(np.abs(np.abs(local) - half) < 1e-12).any(1)]
        elif kind in ('cylinder', 'annular_tube'):
            radius = shape['radius_m'] if kind == 'cylinder' else shape['outer_radius_m']
            half = shape['half_length_m']
            angle = np.linspace(0, 2 * math.pi, 12, endpoint=False)
            rim = [(r * math.cos(a), r * math.sin(a), z) for r in (radius, radius / 2) for a in angle for z in (-half, half)]
            side = [(radius * math.cos(a), radius * math.sin(a), z) for a in angle for z in np.arange(-half, half, spacing)]
            local = np.asarray(rim + side)
        elif kind == 'convex_hull':
            corners = np.asarray(shape['vertices_m'], float).reshape(-1, 3)
            local = corners
            try:
                faces = corners[ConvexHull(corners).simplices]
                local = np.vstack([corners, faces.mean(1), *((faces[:, i] + faces[:, i - 1]) / 2 for i in range(3))])
            except QhullError:
                pass
        else:
            raise ValueError(f'unsupported collision shape {kind}')
        points.append(np.asarray(shape['pose']['xyz'], float) + local @ turn.T)
    points = np.vstack(points)
    points.flags.writeable = False
    return points


def box_points(centre, half, quat, spacing=0.004):
    axes = [np.linspace(-h, h, max(2, int(2 * h / spacing) + 1)) for h in half]
    return np.asarray(centre) + np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3) @ rotation(quat).T


class Arm:
    """Kinematics and collision volumes of the robot file; holds no pile."""

    def __init__(self, path):
        from legophys import robot_file  # Optional native simulator dependency.

        self.world, self.robot = robot_file.load(path)
        self.home = np.asarray(self.world.joints(), float)
        low, high = np.asarray(self.world.arm_limits())[5]
        self.opened, self.fully_open = low + OPEN_FRACTION * (high - low), high
        self.shapes = []
        for link, shapes in enumerate(self.robot.doc['description']['links']):
            for shape in shapes:
                kind, size = shape['kind'], np.asarray(shape['size'], float)
                if kind == 'mesh':
                    corners = np.asarray(shape['vertices'], float).reshape(-1, 3)
                    out = corners - corners.mean(0)
                    out *= 1 + MARGIN / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)
                    data, radius = Delaunay(corners.mean(0) + out), np.linalg.norm(corners, axis=1).max()
                elif kind == 'box':
                    data, radius = size, np.linalg.norm(size)
                elif kind in ('sphere', 'capsule'):
                    data = (size[0], size[1] if kind == 'capsule' else 0.)
                    radius = sum(data)
                else:
                    raise ValueError(f'unsupported arm shape {kind}')
                self.shapes.append((link, kind, np.asarray(shape['pose']['xyz'], float), rotation(shape['pose']['quat']), data, radius + 2 * MARGIN))

    def ik(self, position, heading, seed):
        q, _, _, ok = self.robot.ik(self.world, 'grasp', list(map(float, position)), float(heading), seed=list(map(float, seed)))
        return np.asarray(q[:5]) if ok else None

    def site(self, q, name='grasp'):
        return np.asarray(self.robot.site_pose(self.world, name, q))

    def hits(self, q, tree):
        """Whether any arm shape at joints ``q`` contains one of the points in ``tree``."""
        links = self.world.arm_fk(list(map(float, q)))
        for link, kind, position, turn, data, radius in self.shapes:
            base = rotation(links[link][3:])
            centre = np.asarray(links[link][:3]) + base @ position
            near = tree.query_ball_point(centre, radius)
            if not near:
                continue
            local = (tree.data[near] - centre) @ (base @ turn)
            if kind == 'box':
                inside = (np.abs(local) <= data + MARGIN).all(1)
            elif kind == 'mesh':
                inside = data.find_simplex(local) >= 0
            else:
                local[:, 2] -= np.clip(local[:, 2], -data[1], data[1])
                inside = np.linalg.norm(local, axis=1) <= data[0] + MARGIN
            if inside.any():
                return True
        return False

    def clear(self, waypoints, tree, step=0.04):
        """Joint-linear motion between waypoints touches nothing in ``tree``."""
        for a, b in zip(waypoints, waypoints[1:]):
            count = max(1, int(np.abs(np.subtract(b, a)).max() / step))
            if any(self.hits(a + (b - a) * i / count, tree) for i in range(count + 1)):
                return False
        return True


@dataclass
class Scene:
    """A pile placed in the robot frame."""
    parts: tuple          # raw catalog bytes in body order
    poses: np.ndarray     # [N, 7]
    walls: list           # [centre, half size, wxyz]
    clouds: list = field(init=False)

    def __post_init__(self):
        self.clouds = [surface_points(raw) @ rotation(p[3:]).T + p[:3] for raw, p in zip(self.parts, self.poses)]
        self.wall_points = [box_points(*w) for w in self.walls]

    def others(self, target):
        return np.vstack([*(c for i, c in enumerate(self.clouds) if i != target), *self.wall_points])

    def centre(self, target):
        cloud = self.clouds[target]
        return (cloud.min(0) + cloud.max(0)) / 2


def place_scene(parts, poses, walls, target, azimuth, radius, turn):
    """Put ``target`` at the given azimuth and radius from the arm, with the pile turned by ``turn``."""
    flat = Scene(parts, place_poses(poses, turn, (0., 0.)), [])
    offset = radius * np.array([math.cos(azimuth), math.sin(azimuth)]) - flat.centre(target)[:2]
    c, s, wall_turn = math.cos(turn), math.sin(turn), [math.cos(turn / 2), 0., 0., math.sin(turn / 2)]
    moved = [[[c * p[0] - s * p[1] + offset[0], s * p[0] + c * p[1] + offset[1], p[2]], list(map(float, h)), wall_turn] for p, h in walls]
    return Scene(parts, place_poses(poses, turn, offset), [[list(map(float, p)), h, q] for p, h, q in moved])


def covered(scene, target):
    """How many other pieces have material directly above the target. Recorded, never a reason to refuse."""
    cloud = scene.clouds[target]
    over = cKDTree(cloud[:, :2])
    count = 0
    for i, other in enumerate(scene.clouds):
        if i != target:
            gap, nearest = over.query(other[:, :2], distance_upper_bound=.002)
            near = np.isfinite(gap)
            count += bool((other[near, 2] > cloud[nearest[near], 2] + .001).any() and other[near, 2].max() > cloud[:, 2].max() - .001)
    return count


def upright(pose):
    return np.abs(rotation(pose[3:])[2]).max() > .985


def grasp_sites(cloud, heading):
    """Places along a piece where both pads meet steep sides, nearest its middle first.

    Only the slice under the fingers has to fit the jaws, so the free end of a
    long or partly buried piece is a valid grasp.
    """
    axis = np.array([math.cos(heading), math.sin(heading)])
    middle = (cloud[:, :2].min(0) + cloud[:, :2].max(0)) / 2
    across, along = (cloud[:, :2] - middle) @ axis, (cloud[:, :2] - middle) @ [-axis[1], axis[0]]
    reach = max(0., np.ptp(along) / 2 - .003)
    for offset in sorted(np.arange(-math.floor(reach / .004), math.floor(reach / .004) + 1) * .004, key=abs):
        near = np.abs(along - offset) <= FINGER_HALF_WIDTH
        if near.sum() < 4:
            continue
        side, height = across[near], cloud[near, 2]
        low, high = side.min(), side.max()
        if high - low > MAX_GRASP_WIDTH:
            continue
        levels = []
        for z in np.arange(height.max(), height.min() - 1e-9, -.0005):
            level = side[np.abs(height - z) <= .0011]  # Wider than half the sampling spacing, so both sides appear.
            if len(level) >= 2 and np.ptp(level) >= .8 * (high - low):
                levels.append((z, level.min(), level.max()))
        if not levels:
            continue
        z, left, right = np.array(levels).T
        if np.ptp(z) > .002 and max(abs(np.polyfit(z, edge, 1)[0]) for edge in (left, right)) > MAX_SIDE_SLOPE:
            continue
        grip = max(min((z[0] + z[-1]) / 2, height.mean(), z[0] - .003), z[-1])
        site = max(grip + (PAD_BELOW - PAD_ABOVE) / 2, TABLE_Z + .001 + PAD_BELOW)
        point = middle + axis * (low - JAW_CLEARANCE + .00735) + np.array([-axis[1], axis[0]]) * offset
        yield np.r_[point, site]


def plan_grasp(arm, scene, target, rng):
    """Any piece with a reachable, collision-free grasp qualifies, including one under other pieces."""
    tree, cloud = cKDTree(scene.others(target)), scene.clouds[target]
    turn = rotation(scene.poses[target][3:])
    edge = turn[:2, np.argmax(np.linalg.norm(turn[:2], axis=0))]  # The most horizontal body axis.
    yaw = math.atan2(edge[1], edge[0])
    why = 'no graspable sides'
    for quarter in rng.permutation(4):
        heading = yaw + quarter * math.pi / 2
        for site in grasp_sites(cloud, heading):
            at = arm.ik(site, heading, arm.home)
            above = None if at is None else next((q for dz in np.arange(.05, .0149, -.005)
                                                  if (q := arm.ik(site + [0, 0, dz], heading, np.r_[at, 0.])) is not None), None)
            if above is None:
                why = 'grasp out of reach'
                continue
            path = [np.r_[arm.home[:5], arm.opened], np.r_[above, arm.opened], np.r_[at, arm.opened], np.r_[at, CLOSED]]
            if not arm.clear(path[1:3], tree, step=.1) or not arm.clear(path, tree):
                why = 'arm would hit another piece'
                continue
            return dict(heading=heading, above=above, at=at)
    raise NoPlan(why)


def carry_path(arm, start, heading, offset, goal, drop, seed):
    """Joints carrying a held piece to ``goal``, then down by ``drop``; the gripper turns with the arm's azimuth."""
    azimuth = math.atan2(start[1], start[0])

    def pose(xy):
        site = np.asarray(xy) + offset
        for _ in range(3):
            turn = math.atan2(site[1], site[0]) - azimuth
            c, s = math.cos(turn), math.sin(turn)
            site = np.asarray(xy) + np.array([[c, -s], [s, c]]) @ offset
        return site, heading + turn
    end, _ = pose(goal)
    a, b = math.atan2(start[1], start[0]), math.atan2(end[1], end[0])
    r0, r1 = np.linalg.norm(start[:2]), np.linalg.norm(end)
    count = max(2, int(max(abs(b - a) * max(r0, r1), abs(r1 - r0)) / .005))
    across, down = [], []
    for u in np.arange(1, count + 1) / count:  # An arc about the base stays inside the reach band.
        angle, radius = a + (b - a) * u, r0 + (r1 - r0) * u
        q = arm.ik([radius * math.cos(angle), radius * math.sin(angle), start[2]], heading + angle - azimuth, seed)
        if q is None:
            return None
        seed = np.r_[q, CLOSED]
        across.append(seed)
    count = max(1, int(drop / .002))
    for i in range(1, count + 1):
        q = arm.ik([*end, start[2] - drop * i / count], heading + b - azimuth, seed)
        if q is None:
            return None
        seed = np.r_[q, CLOSED]
        down.append(seed)
    return across, down, heading + b - azimuth


def plan_place(arm, scene, target, rng):
    if not upright(scene.poses[target]):
        raise NoPlan('piece is too tilted to set down flat')
    grasp = plan_grasp(arm, scene, target, rng)
    others, cloud = scene.others(target), scene.clouds[target]
    tree = cKDTree(others)
    body = scene.poses[target][:2]
    reach = np.linalg.norm(cloud[:, :2] - body, axis=1).max()
    lift = arm.site(np.r_[grasp['above'], CLOSED])[:3]
    grid = [(r * math.cos(a), r * math.sin(a)) for r in np.arange(.15, .261, .01) for a in np.radians(np.arange(-90, 91, 5))]
    low = others[others[:, 2] < TABLE_Z + .05]
    gaps = cKDTree(low[:, :2]).query(grid)[0]
    goals = [np.asarray(g) for g, gap in zip(grid, gaps) if gap > max(.045, reach + .02) and np.linalg.norm(np.subtract(g, body)) > .05]
    if not goals:
        raise NoPlan('no clear place on the table')
    rng.shuffle(goals)
    for goal in goals[:8]:
        drop = lift[2] - arm.site(np.r_[grasp['at'], CLOSED])[2] + cloud[:, 2].min() - TABLE_Z
        path = carry_path(arm, lift, grasp['heading'], lift[:2] - body, goal, drop, np.r_[grasp['above'], CLOSED])
        if path and arm.clear([np.r_[grasp['above'], CLOSED], *path[0][::3], path[0][-1], path[1][-1]], tree):
            return dict(grasp, goal=goal.tolist())
    raise NoPlan('no reachable place goal')


def push_stroke(arm, cloud, centre, goal, seed, gap=.014, past=.016, tip=.007):
    """Closed-jaw stroke that slides a piece from ``centre`` to ``goal``."""
    travel = np.asarray(goal) - centre[:2]
    direction = travel / np.linalg.norm(travel)
    back = ((cloud[:, :2] - centre[:2]) @ -direction).max()
    bottom, height = cloud[:, 2].min(), np.ptp(cloud[:, 2])
    z = max(bottom + max(.0015, .35 * height), TABLE_Z + .0015) + tip
    start, end = np.r_[centre[:2] - direction * (back + gap), z], np.r_[goal - direction * (back + gap - past), z]
    for quarter in (1, 0, -1, 2):
        heading = math.atan2(direction[1], direction[0]) + quarter * math.pi / 2
        q, path = arm.ik(start + [0, 0, .05], heading, seed), []
        above = q
        count = max(1, int(np.linalg.norm(end - start) / .002))
        for i in range(count + 1):
            q = None if q is None else arm.ik(start + (end - start) * i / count, heading, np.r_[q, CLOSED])
            if q is None:
                break
            path.append(np.r_[q, CLOSED])
        leave = None if q is None else arm.ik(end + [0, 0, .05], heading, path[-1])
        if leave is not None:
            return dict(above=np.r_[above, CLOSED], path=path, leave=np.r_[leave, CLOSED], length=float(np.linalg.norm(end - start)))
    return None


def plan_push(arm, scene, target, rng):
    cloud, centre = scene.clouds[target], scene.centre(target)
    height, bottom = np.ptp(cloud[:, 2]), cloud[:, 2].min()
    if height < .005 or bottom > TABLE_Z + .003 or not upright(scene.poses[target]):
        raise NoPlan('piece cannot slide on the table')
    others = scene.others(target)
    level = cKDTree(others[others[:, 2] > bottom + .0015][:, :2])
    tree, own = cKDTree(others), cKDTree(np.vstack([others, cloud]))
    footprint = cloud[::3, :2]
    why = 'no clear push direction'
    for angle in rng.permutation(16) * math.pi / 8 + rng.uniform(0, math.pi / 8):
        direction, distance = np.array([math.cos(angle), math.sin(angle)]), rng.uniform(.02, .05)
        goal = centre[:2] + direction * distance
        if not .14 <= np.linalg.norm(goal) <= .28 or np.ptp(cloud[:, :2] @ direction) < 1.1 * height:  # Tall pieces tip.
            continue
        if min(level.query(footprint + direction * distance * s)[0].min() for s in np.linspace(0, 1, 6)) < .003:
            continue
        stroke = push_stroke(arm, cloud, centre, goal, arm.home)
        if stroke is None:
            why = 'push out of reach'
            continue
        if (arm.clear([np.r_[arm.home[:5], CLOSED], stroke['above'], stroke['path'][0]], own)
                and arm.clear(stroke['path'][::3] + [stroke['leave']], tree)):
            return dict(stroke, goal=goal.tolist())
        why = 'arm would hit another piece'
    raise NoPlan(why)


class WristView:
    """Which piece each wrist-camera ray sees first, from collision shapes; no image is rendered."""

    def __init__(self, arm, scene):
        import mujoco  # Optional simulation dependency.

        self.mj = mujoco
        spec = mujoco.MjSpec.from_string(arm.robot.doc['mjcf_source'])
        flags = dict(contype=0, conaffinity=0, group=1)
        for i, raw in enumerate(scene.parts):
            body = spec.worldbody.add_body(name=f'piece{i}', mocap=True)
            for k, shape in enumerate(json.loads(raw)['shapes']):
                pose = dict(pos=shape['pose']['xyz'], quat=shape['pose']['quat'], **flags)
                if shape['kind'] == 'box':
                    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=shape['half_extents_m'], **pose)
                elif shape['kind'] == 'convex_hull':
                    spec.add_mesh(name=f'piece{i}_{k}', uservert=np.ravel(shape['vertices_m']))
                    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'piece{i}_{k}', **pose)
                else:
                    radius = shape.get('radius_m', shape.get('outer_radius_m'))
                    body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[radius, shape['half_length_m'], 0], **pose)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.mocap = [self.model.body(f'piece{i}').mocapid[0] for i in range(len(scene.parts))]
        self.joints = [self.model.joint(j['name']).qposadr[0] for j in arm.robot.joints]
        self.camera = self.model.camera('wrist_cam').id
        focal = 240 / math.tan(math.radians(self.model.cam_fovy[self.camera]) / 2)
        x, y = np.meshgrid(np.arange(2, 640, 4), np.arange(2, 480, 4))
        rays = np.c_[(x.ravel() - 320) / focal, -(y.ravel() - 240) / focal, -np.ones(x.size)]
        self.rays = rays / np.linalg.norm(rays, axis=1)[:, None]

    def pixels(self, q, poses, target):
        """Visible target pixels in a 640x480 frame. The camera's own housing is not an obstacle."""
        self.data.qpos[self.joints] = q
        self.data.mocap_pos[self.mocap], self.data.mocap_quat[self.mocap] = poses[:, :3], poses[:, 3:]
        self.mj.mj_fwdPosition(self.model, self.data)
        turn = self.data.cam_xmat[self.camera].reshape(3, 3)
        hit, distance = np.full(len(self.rays), -1, np.int32), np.zeros(len(self.rays))
        self.mj.mj_multiRay(self.model, self.data, self.data.cam_xpos[self.camera], (self.rays @ turn.T).ravel(), np.array([1, 1, 1, 0, 0, 0], np.uint8),
                            True, self.model.body('camera_mount').id, hit, distance, None, len(self.rays), 10.)
        return 16 * int(((hit >= 0) & (self.model.geom_bodyid[hit] == self.model.body(f'piece{target}').id)).sum())


def image_position(camera, point, fovy):
    """Normalized image coordinates (0.5, 0.5 is the centre) and distance, or None behind the camera."""
    local = rotation(camera[3:]).T @ (np.asarray(point) - camera[:3])
    if local[2] > -1e-6:
        return None
    focal = .5 / math.tan(math.radians(fovy) / 2)
    return .5 + focal * local[0] / -local[2] * 480 / 640, .5 - focal * local[1] / -local[2], float(np.linalg.norm(local))


def plan_view(arm, scene, target, rng):
    centre, others = scene.centre(target), scene.others(target)
    tree, wrist = cKDTree(np.vstack([others, scene.clouds[target]])), WristView(arm, scene)
    fovy = float(wrist.model.cam_fovy[wrist.camera])
    out = centre[:2] / np.linalg.norm(centre[:2])
    options = [(dz, back, side, turn) for dz in np.arange(.04, .105, .01) for back in np.arange(-.08, .081, .02)
               for side in np.arange(-.06, .061, .02) for turn in np.radians((-60, -30, 0, 30, 60))]
    why = 'no centred view in reach'
    for i in rng.permutation(len(options)):
        dz, back, side, turn = options[i]
        site = np.r_[centre[:2] - out * back + np.array([-out[1], out[0]]) * side, centre[2] + dz]
        heading = math.atan2(out[1], out[0]) + turn
        q = arm.ik(site, heading, arm.home)
        if q is None:
            continue
        q = np.r_[q, CLOSED]
        seen = image_position(arm.site(q, 'wrist_cam'), centre, fovy)
        if seen is None or max(abs(seen[0] - .5), abs(seen[1] - .5)) > .1 or not .10 <= seen[2] <= .15:
            continue
        up = arm.ik(np.r_[site[:2], max(site[2], others[:, 2].max() + .06)], heading, q)
        path = [np.r_[arm.home[:5], CLOSED], *([] if up is None else [np.r_[up, CLOSED]]), q]
        if not arm.clear(path, tree):
            why = 'arm would hit a piece'
        elif wrist.pixels(q, scene.poses, target) < 1.1 * VIEW_PIXELS:
            why = 'piece is hidden or too small'
        else:
            return dict(path=path[1:], wrist=wrist, fovy=fovy)
    raise NoPlan(why)


PLANNERS = dict(view=plan_view, grasp=plan_grasp, push=plan_push, place=plan_place)


def base_is_clear(arm, scene):
    """Nothing lies in the robot's base or in the arm at its start position."""
    points = np.vstack([*scene.clouds, *scene.wall_points])
    near = (np.linalg.norm(points[:, :2], axis=1) < .085) | ((points[:, 0] < 0) & (points[:, 0] > -.12) & (np.abs(points[:, 1]) < .07))
    return not near.any() and not arm.hits(np.r_[arm.home[:5], CLOSED], cKDTree(points)) and not arm.hits(np.r_[arm.home[:5], arm.opened], cKDTree(points))


def plan(arm, scene, command, target, rng):
    if not base_is_clear(arm, scene):
        raise NoPlan('pile overlaps the robot base')
    return PLANNERS[command](arm, scene, target, rng)
