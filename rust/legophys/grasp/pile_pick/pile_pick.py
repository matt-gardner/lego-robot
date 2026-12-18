"""SO-101 pick-and-place from an accepted v13-rim production pile (legophys, native Rust dynamics only).

World construction (no engine change): the arm exists only in from_compiled worlds, and add_static_box refuses
non-catalog worlds ("requires a catalog world (from_catalog_part)"), so the v13 rim boxes are appended to the robot
file's compiled description["fixed"] as kind "box" geoms (same table plane, z = -0.003). The pile (pile.json final
poses, zero velocity, sha-checked manifests) and its rim are translated by OFFSET so the pile sits in the arm's reach.
"""
import hashlib, json, math, os, sys
from pathlib import Path
import numpy as np
import legophys
from legophys import robot_file

HERE = Path(__file__).resolve().parent
ROBOT = Path(os.environ["ROBOT_FILE"]) if os.environ.get("ROBOT_FILE") else HERE.parents[1] / "robot" / "so101.legophys-robot.json"
PILE = Path(os.environ.get("PILE", "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0613-list26/"
                                  "batch_1430-1469/seed_01434/pile_0001"))
OFFSET = np.array([float(os.environ.get("OFFX", 0.22)), float(os.environ.get("OFFY", 0.0)), 0.0])
# Rigid pile placement: rotate the whole pile + rim about the vertical axis through the pile-frame origin by YAW[0]
# (rad; env PILE_YAW_DEG), then translate by OFFSET. Gravity is vertical, so this is the same physical scene.
YAW = [math.radians(float(os.environ.get("PILE_YAW_DEG", "0")))]


def unplace(xyz, wxyz):
    """World pose -> pile-frame pose (inverse of place under the current YAW/OFFSET)."""
    c, s_ = math.cos(-YAW[0]), math.sin(-YAW[0])
    x = np.asarray(xyz, float) - OFFSET
    xp = np.array([c * x[0] - s_ * x[1], s_ * x[0] + c * x[1], x[2]])
    w1, x1, y1, z1 = math.cos(-YAW[0] / 2), 0.0, 0.0, math.sin(-YAW[0] / 2); w2, x2, y2, z2 = wxyz
    q = np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                  w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
    return xp, q / np.linalg.norm(q)


def place(xyz, wxyz=None):
    """Pile-frame pose -> world pose under the rigid placement (YAW, OFFSET)."""
    c, s_ = math.cos(YAW[0]), math.sin(YAW[0])
    x = np.asarray(xyz, float)
    xw = np.array([c * x[0] - s_ * x[1], s_ * x[0] + c * x[1], x[2]]) + OFFSET
    if wxyz is None:
        return xw
    qz = np.array([math.cos(YAW[0] / 2), 0.0, 0.0, math.sin(YAW[0] / 2)])
    w1, x1, y1, z1 = qz; w2, x2, y2, z2 = wxyz
    q = np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                  w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
    return xw, q / np.linalg.norm(q)


def yaw_quat():
    return [math.cos(YAW[0] / 2), 0.0, 0.0, math.sin(YAW[0] / 2)]
TABLE_Z = -0.003
# Gravity feed-forward for the measured-servo robot (A, jaw-land @2102a9b: kp 16, arm sags ~36 mrad):
# command q* + G(q*)/kp on the five arm joints (World.arm_gravity_torque), gripper as is. On by default when the
# wheel has the API; GRAVITY_FF=0 disables. With the old kp 998 file the correction is ~0.6 mrad.
GRAVITY_FF = os.environ.get("GRAVITY_FF", "1") != "0"


def ff(w, q):
    g = np.asarray(list(q), float)
    if GRAVITY_FF and hasattr(w, "arm_gravity_torque"):
        G, kp = w.arm_gravity_torque([float(x) for x in g])
        g[:5] += np.asarray(G[:5]) / kp
    return [float(x) for x in g]


def control(w, q):
    """w.control with gravity feed-forward (see ff)."""
    w.control(ff(w, q))


def quat_rot(q):
    w_, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w_ * z), 2 * (x * z + w_ * y)],
                     [2 * (x * y + w_ * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w_ * x)],
                     [2 * (x * z - w_ * y), 2 * (y * z + w_ * x), 1 - 2 * (x * x + y * y)]])


def build():
    blob = ROBOT.read_bytes()
    doc = json.loads(blob)
    pile = json.loads((PILE / "pile.json").read_text())
    rim = pile["scene"]["rim"]["boxes"]
    desc = json.loads(json.dumps(doc["description"]))
    if os.environ.get("ARM_DT"):
        desc["dt"] = float(os.environ["ARM_DT"])
    for c, h in rim:
        desc["fixed"].append({"kind": "box", "pose": {"quat": yaw_quat(), "xyz": place(c).tolist()},
                              "size": list(map(float, h)), "vertices": []})
    w = legophys.World.from_compiled(doc["mjcf_source"], json.dumps(desc, allow_nan=False))
    robot = robot_file.Robot(doc, hashlib.sha256(blob).hexdigest())
    pieces = PILE.parent / "pieces"
    texts, ids = [], []
    start = np.load(os.environ["START_POSES"]) if os.environ.get("START_POSES") else None   # world poses (sequential clearing)
    # START_POSES_PILE: previous end state in the PILE frame (per-target base pose: re-placed rigidly by YAW/OFFSET)
    start_pile = np.load(os.environ["START_POSES_PILE"]) if os.environ.get("START_POSES_PILE") else None
    for k, (row, pose) in enumerate(zip(pile["plan"], pile["final_poses_xyzwxyz"])):
        b = (pieces / f"{row['part_id']}.json").read_bytes()
        if hashlib.sha256(b).hexdigest() != row["manifest_sha256"]:
            raise RuntimeError(f"manifest sha mismatch {row['part_id']}")
        t = b.decode()
        if start is not None:
            xw, qw = np.asarray(start[k][:3], float), np.asarray(start[k][3:], float)
        elif start_pile is not None:
            xw, qw = place(start_pile[k][:3], start_pile[k][3:])
        else:
            xw, qw = place(pose[:3], pose[3:])
        ids.append(w.add_catalog_part(t, xw.tolist(), list(map(float, qw))) - 1)
        texts.append(t)
    assert ids == list(range(len(ids))), ids[:5]
    return w, robot, pile, texts, [[place(c).tolist(), h, yaw_quat()] for c, h in rim]


def local_bounds(texts):
    """Per-part local collision AABB corners (engine's own bounds)."""
    out = []
    for t in texts:
        lo, hi = (np.asarray(v) for v in legophys.World.from_catalog_part(t, xyz=[0, 0, 1], wxyz=[1, 0, 0, 0])
                  .body_mass_properties()[0]["collision_bounds_m"])
        out.append((lo, hi))
    return out


def world_aabb(pose, lo, hi):
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    W = c @ quat_rot(pose[3:]).T + pose[:3]
    return W.min(0), W.max(0)


def shape_points(text):
    """Local sample points of every collision leaf (box corners, hull vertices, cylinder/tube rim points)."""
    man = json.loads(text)
    pts = []
    for s in man["shapes"]:
        pos, R = np.asarray(s["pose"]["xyz"], float), quat_rot(np.asarray(s["pose"]["quat"], float))
        if s["kind"] == "box":
            he = np.asarray(s["half_extents_m"], float)
            pts += [pos + R @ (he * np.array(c)) for c in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)]
        elif s["kind"] in ("cylinder", "annular_tube"):
            rr = s["radius_m"] if s["kind"] == "cylinder" else s["outer_radius_m"]; hl = s["half_length_m"]
            pts += [pos + R @ np.array([rr * math.cos(a), rr * math.sin(a), z]) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)
                    for z in (-hl, hl)]
        elif s["kind"] == "convex_hull":
            pts += [pos + R @ v for v in np.asarray(s["vertices_m"], float).reshape(-1, 3)]
    return np.asarray(pts)


def world_points(P, locs):
    return [loc @ quat_rot(P[i][3:]).T + P[i][:3] for i, loc in enumerate(locs)]


def exposure(i, wp, margin=0.010, depth=0.008):
    """Count other parts with a sample point inside target i's xy footprint (+margin) and above its top - depth."""
    from scipy.spatial import Delaunay
    me = wp[i]
    top = me[:, 2].max()
    xy = me[:, :2]
    c = xy.mean(0)
    grown = c + (xy - c) * (1 + margin / max(1e-4, float(np.linalg.norm(xy - c, axis=1).max())))
    try:
        hull = Delaunay(grown)
    except Exception:
        return 99, []
    hit = []
    for j, pts in enumerate(wp):
        if j == i:
            continue
        sel = pts[pts[:, 2] > top - depth]
        if len(sel) and (hull.find_simplex(sel[:, :2]) >= 0).any():
            hit.append(j)
    return len(hit), hit


if __name__ == "__main__" and sys.argv[1] == "survey":
    w, robot, pile, texts, rim = build()
    print("bodies", len(w.poses()), "dt", w.dt, "rim", rim)
    P0 = np.asarray(w.poses())
    w.control(list(w.joints()))
    w.step(round(0.5 / w.dt))
    P = np.asarray(w.poses())
    disp = np.linalg.norm(P[:, :3] - P0[:, :3], axis=1) * 1e3
    print("settle 0.5 s: max disp mm %.3f (body %d), p90 %.3f; max speed %.4f" % (disp.max(), disp.argmax(), np.percentile(disp, 90),
          np.linalg.norm(np.asarray(w.velocities())[:, :3], axis=1).max()))
    lb = local_bounds(texts)
    locs = [shape_points(t) for t in texts]
    wp = world_points(P, locs)
    rows = []
    for i in range(len(P)):
        lo, hi = wp[i].min(0), wp[i].max(0)
        r = float(np.hypot(*((lo[:2] + hi[:2]) / 2)))
        ncov, cov = exposure(i, wp)
        ext = hi - lo
        zax = quat_rot(P[i][3:])[:, 2]
        rows.append((i, pile["plan"][i]["part_id"], r, ncov, ext * 1e3, hi[2] * 1e3, abs(zax[2]), cov))
    for x in sorted(rows, key=lambda x: (x[3], -x[5])):
        if x[3] == 0 and 0.14 <= x[2] <= 0.29:
            print("cand %3d %-12s r %.3f top %.1f mm ext %s |z.z| %.3f" % (x[0], x[1], x[2], x[5], np.round(x[4], 1), x[6]))
    print("exposed total", sum(1 for x in rows if x[3] == 0))
    np.save(HERE / "settled_poses.npy", P)
