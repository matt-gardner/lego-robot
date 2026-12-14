"""Capture the Rust benchmark at 500 Hz and render collision surfaces at 25 fps."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET
from tempfile import TemporaryDirectory
from time import perf_counter

import av
import cv2
import mujoco
import numpy as np
from legophys import World
from so101.review_geometry import body_meshes

HERE = Path(__file__).resolve().parent
TAPE = HERE.parents[1] / "outputs/solid_brick_v1/after-100/drops.json"
MODEL = HERE / "primitives-3001/model.xml"
FPS, WIDTH, HEIGHT = 25, 1280, 800
PALETTE = np.array([[246, 78, 68], [60, 159, 246], [253, 196, 49], [29, 198, 152],
                    [244, 125, 44], [190, 139, 244], [224, 236, 247]], np.uint8)


def live_clearance(existing, placements):
    # Enclose the entire 3001, including stud tops, in its rotated local box.
    bounds = []
    shifts = {}
    def envelope(xyz, quat):
        mat = np.empty(9)
        mujoco.mju_quat2Mat(mat, np.asarray(quat))
        r = mat.reshape(3, 3)
        center = np.asarray(xyz) - r[:, 2]*0.004
        radius = np.abs(r) @ np.array([0.016, 0.008, 0.0056])
        return center-radius, center+radius
    for p in existing:
        bounds.append(envelope(p[:3], p[3:]))
    for item in placements:
        xyz = item["position_m"]
        lo, hi = envelope(xyz, item["quaternion"])
        top = -0.003
        for a, b in bounds:
            if (hi[:2] >= a[:2]).all() and (lo[:2] <= b[:2]).all():
                top = max(top, b[2])
        dz = max(0., top + 0.001 - lo[2])
        if dz:
            shifts[item["instance_id"]] = dz
            xyz[2] += dz
        bounds.append(envelope(xyz, item["quaternion"]))
    return shifts


def certify_batch(model, existing, placements):
    """Independently bound the union of the 16 oriented solids per body."""
    def matrix(q):
        m = np.empty(9)
        mujoco.mju_quat2Mat(m, np.asarray(q))
        return m.reshape(3, 3)

    frames = np.array([matrix(q) for q in model.geom_quat])
    boxes = model.geom_type == mujoco.mjtGeom.mjGEOM_BOX
    assert model.ngeom == 16 and np.all(boxes | (model.geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER))
    def bound(xyz, quat):
        rot = matrix(quat)
        centers = model.geom_pos @ rot.T + xyz
        axes = rot @ frames
        radii = np.einsum("ijk,ik->ij", abs(axes), model.geom_size)
        size = model.geom_size[~boxes]
        cyl = axes[~boxes]
        radii[~boxes] = (size[:, :1]*np.hypot(cyl[:, :, 0], cyl[:, :, 1])
                         + size[:, 1:2]*abs(cyl[:, :, 2]))
        return (centers-radii).min(0), (centers+radii).max(0)

    prior = [bound(row[:3], row[3:]) for row in existing]
    minimum = np.inf
    for item in placements:
        lo, hi = bound(item["position_m"], item["quaternion"])
        margin = lo[2] + 0.003
        for a, b in prior:
            margin = min(margin, np.maximum(a-hi, lo-b).max())
        if not margin > 0:
            raise ValueError(f"uncertified insertion {item['instance_id']}: {margin}")
        minimum = min(minimum, margin)
        prior.append((lo, hi))
    return minimum


def capture(out, clear=False):
    world = World.primitive_3001()
    events = {round(e["simulation_time_s"] * 500): json.dumps(e["placements"])
              for e in json.loads(TAPE.read_text())["events"]}
    times = np.arange(4501) / 500
    poses = np.full((len(times), 100, 7), np.nan)
    depth = np.zeros(len(times) - 1)
    elapsed = 0.
    shifts = {}
    insertion_peak = 0.
    clearance = np.inf
    impact_peak = 0.
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    recorded = []
    for tick in range(len(times)):
        if tick in events:
            existing = world.poses()
            placements = json.loads(events[tick])
            if clear:
                shifts.update(live_clearance(existing, placements))
                clearance = min(clearance, certify_batch(model, existing, placements))
                recorded.append(dict(tick=tick, placements=[dict(id=p["instance_id"],
                    xyz_m=p["position_m"], wxyz=p["quaternion"]) for p in placements]))
            world.add_event(json.dumps(placements))
        p = world.poses()
        poses[tick, :len(p)] = p
        if tick < len(depth):
            start = perf_counter()
            depth[tick] = world.step(1) * 1000
            elapsed += perf_counter() - start
            if tick in events:
                for _, b, gap in world.contacts():
                    if b > len(existing):
                        insertion_peak = max(insertion_peak, -1000*gap)
                    else:
                        impact_peak = max(impact_peak, -1000*gap)
                if clear and insertion_peak > 0:
                    raise ValueError(f"spawn collision at tick {tick}")
            else:
                impact_peak = max(impact_peak, depth[tick])
    assert np.isfinite(poses[1200:]).all()
    np.savez_compressed(out / "poses.npz", time_s=times, xyz_m_wxyz=poses, overlap_mm=depth)
    drift = np.linalg.norm(poses[2700:, :, :3] - poses[2700, :, :3], axis=2)
    meta = dict(engine="legophys World.primitive_3001", pieces=100,
                seed=json.loads(TAPE.read_text())["seed"], spawns=recorded,
                minimum_certified_gap_mm=1000*clearance if clear else None,
                subsequent_contact_peak_mm=impact_peak,
                version=3 if clear else 2, spawn_z_adjustments_m=shifts,
                insertion_peak_mm=insertion_peak,
                depth_stage="pre-integration after deep-contact refresh, before position correction",
                peak_time_s=depth.argmax()/500,
                collision="5 boxes, 8 cylinders, 3 hollow tubes per brick",
                source_sha256={f.name: sha256(f.read_bytes()).hexdigest() for f in (MODEL, TAPE)},
                step_wall_s=elapsed, peak_overlap_mm=depth.max(), hold_overlap_mm=depth[2700:].max(),
                hold_drift_mm=1000*drift.max(), spawn_end_s=2.4, hold_start_s=5.4,
                duration_s=9, fps=FPS, frames=225, pose_rate_hz=500,
                pose_order="tape insertion; NaN before spawn; xyz m, quaternion wxyz")
    (out / "demo.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta, flush=True)


def mixed_capture(out, family):
    from mjcf_scene import load

    assets = family.parents[3] / "assets/robot-model/assets"
    xml = family / "model.xml"
    state = family / "integration_state.json"
    tree = ET.parse(xml)
    tree.find("compiler").set("meshdir", str(assets.resolve()))
    model = mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    q = np.array(json.loads(state.read_text())["qpos"])
    bodies = q[6:].reshape(-1, 7)
    rng = np.random.default_rng(3001)
    triangles = []
    bounds = []
    rotation = np.empty(9)
    count = 0
    for i, body in enumerate(bodies):
        bid = model.jnt_bodyid[i+6]
        group = np.flatnonzero((model.geom_bodyid == bid) & (model.geom_group == 3))
        active = np.flatnonzero((model.geom_bodyid == bid) & (model.geom_contype | model.geom_conaffinity))
        solids = [g for g in active if "__solid_" in model.geom(g).name]
        np.testing.assert_array_equal(group, solids or active.tolist())
        count += len(group)
        meshes = []
        for g in group:
            mesh = model.geom_dataid[g]
            assert mesh >= 0
            v, f = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
            vertices = model.mesh_vert[v:v + model.mesh_vertnum[mesh]]
            faces = model.mesh_face[f:f + model.mesh_facenum[mesh]]
            mujoco.mju_quat2Mat(rotation, model.geom_quat[g])
            meshes.append(vertices[faces] @ rotation.reshape(3, 3).T + model.geom_pos[g])
        points = np.concatenate(meshes).reshape(-1, 3)
        triangles.append(points*1000)
        body[3:] = rng.normal(size=4)
        body[3:] /= np.linalg.norm(body[3:])
        mujoco.mju_quat2Mat(rotation, body[3:])
        rotated = points @ rotation.reshape(3, 3).T
        lo, hi = rotated.min(0), rotated.max(0)
        for _ in range(1000):
            body[:3] = rng.uniform([0.18, 0.01, 0.04], [0.26, 0.09, 0.15])
            if all(np.any((body[:3]+lo > b+0.003) | (body[:3]+hi < a-0.003)) for a, b in bounds):
                break
        else:
            raise ValueError("could not place all mesh bounds without overlap")
        bounds.append((body[:3]+lo, body[:3]+hi))
    np.savez_compressed(out / "meshes.npz", *triangles)
    world, names, _, dt = load(xml, assets, q)
    assert dt == 0.0005 and len(names) == len(triangles)
    times = np.arange(18001) * dt
    poses = np.empty((len(times), len(names), 7))
    depth = np.zeros(len(times)-1)
    elapsed = 0.
    for tick in range(len(times)):
        poses[tick] = world.poses()
        if tick < len(depth):
            start = perf_counter()
            depth[tick] = world.step(1)*1000
            elapsed += perf_counter() - start
    assert np.isfinite(poses).all()
    np.savez_compressed(out / "poses.npz", time_s=times, xyz_m_wxyz=poses, overlap_mm=depth)
    drift = np.linalg.norm(poses[10800:, :, :3]-poses[10800, :, :3], axis=2)
    meta = dict(engine="legophys World.from_compiled", pieces=len(names), family=family.name,
                collision=f"{count} convex mesh hulls; display uses source collision triangles",
                source_sha256={f.name: sha256(f.read_bytes()).hexdigest() for f in (xml, state)},
                step_wall_s=elapsed, peak_overlap_mm=depth.max(), hold_overlap_mm=depth[10800:].max(),
                arm_overlap_mm=world.arm_depth()*1000, hold_drift_mm=1000*drift.max(),
                spawn_end_s=0, hold_start_s=5.4, duration_s=9, fps=FPS, frames=225,
                pose_rate_hz=2000, pose_order=names, seed=3001)
    (out / "demo.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta, flush=True)


def render(out):
    meta = json.loads((out / "demo.json").read_text())
    poses = np.load(out / "poses.npz")["xyz_m_wxyz"]
    cv2.setNumThreads(1)
    with TemporaryDirectory() as tmp:
        lib = Path(tmp) / "draw.so"
        subprocess.run(["cc", "-shared", "-fPIC", "-O3", str(HERE / "demo.c"), "-o", str(lib)], check=True)
        draw = ct.CDLL(str(lib)).draw
        draw.restype = None
        draw.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
    mixed = "family" in meta
    if mixed:
        with np.load(out / "meshes.npz") as meshes:
            models = [meshes[k] for k in meshes.files]
    else:
        models = [np.concatenate(body_meshes(MODEL, "object_00000", 3)).reshape(-1, 3)] * 100
    sizes = np.array([len(m) for m in models])
    colors = np.repeat(PALETTE[np.arange(len(models)) % len(PALETTE)], sizes//3, axis=0)
    # Fit a single camera to the full trace with a circumscribed body margin.
    a, e = np.radians([-68, 47])
    toward = np.array([np.cos(a)*np.cos(e), np.sin(a)*np.cos(e), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0])
    camera = np.stack([right, np.cross(right, toward), toward], axis=1)
    trajectory = poses[:, :, :3] @ camera * 1000
    radius = np.array([np.linalg.norm(m, axis=1).max() for m in models])[:, None] if mixed else 21
    low = np.nanmin(trajectory-radius, axis=(0, 1))
    high = np.nanmax(trajectory+radius, axis=(0, 1))
    scale = min((WIDTH-56)/(high[0]-low[0]), (HEIGHT-106)/(high[1]-low[1]))
    offset = np.array([WIDTH/2, HEIGHT/2+12, 0]) - scale*(high+low)/2
    start = perf_counter()
    with av.open(str(out / "pile.mp4"), "w") as video:
        stream = video.add_stream("libx264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        stream.thread_count = 2
        stream.options = {"crf": "16", "preset": "fast"}
        for index, sample in enumerate(poses[:-1:meta["pose_rate_hz"]//FPS]):
            bodies = sample[np.isfinite(sample[:, 0])]
            image = np.full((HEIGHT, WIDTH, 3), [24, 34, 48], np.uint8)
            depth = np.full((HEIGHT, WIDTH), -np.inf, np.float32)
            screen = np.empty((sizes[:len(bodies)].sum(), 3), np.float32)
            rot = np.empty(9)
            cursor = 0
            for i, p in enumerate(bodies):
                tris = models[i]
                mujoco.mju_quat2Mat(rot, p[3:])
                screen[cursor:cursor+len(tris)] = np.einsum("ij,jk->ik", tris, rot.reshape(3, 3).T @ camera * scale) + (p[:3]*1000 @ camera)*scale + offset
                cursor += len(tris)
            if not np.isfinite(screen).all():
                raise ValueError("nonfinite projected geometry")
            draw(WIDTH, HEIGHT, image.ctypes.data, depth.ctypes.data, screen.size//9,
                 screen.ctypes.data, colors.ctypes.data)
            t = index / FPS
            phase = "DROP" if t < (0.2 if mixed else 2.4) else "SETTLE" if t < 5.4 else "HOLD"
            def label(text, x, y, size=0.63):
                cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size,
                            (224, 235, 245), 1, cv2.LINE_AA)
            title = "MIXED PARTS     /     COLLISION MESHES" if mixed else "3001     +     HOLLOW COLLISION SURFACES"
            label("LEGOPHYS   /   " + title, 30, 38)
            label(f"{phase}     {len(bodies):03d} / {len(models)}     {t:05.2f} s     1x", 780, 38)
            cv2.line(image, (30, HEIGHT-30), (30+round(50*scale), HEIGHT-30), (119, 220, 208), 3)
            label("50 mm", 42+round(50*scale), HEIGHT-24)
            if index in (30, 200):
                cv2.imwrite(str(out / ("falling.png" if index == 30 else "pile.png")), image[:, :, ::-1])
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)
    meta["render_encode_wall_s"] = perf_counter() - start
    meta["extension_sha256"] = sha256(Path(__import__("legophys").__file__).read_bytes()).hexdigest()
    with av.open(str(out / "pile.mp4")) as video:
        assert video.streams.video[0].codec_context.name == "h264"
        assert sum(1 for _ in video.decode(video=0)) == meta["frames"]
    (out / "demo.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--family", type=Path)
    parser.add_argument("--live-clearance", action="store_true")
    args = parser.parse_args()
    if not args.render_only:
        args.out.mkdir(parents=True, exist_ok=False)
        if args.family:
            mixed_capture(args.out, args.family)
        else:
            capture(args.out, args.live_clearance)
    render(args.out)
