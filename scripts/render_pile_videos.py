"""Render pile settling videos (Review-page presentation only).

Production FrameRenderer (metal_ad_rgb, reuse_meshes=True) with the unchanged policy
profile (behavior_live_rgb.known_render_profile: 320x240, 64 spp, depth 12) unless
--spp overrides samples (labelled). Fixed overview camera NAMED "wrist_cam" only
because FrameRenderer hard-codes that name. Each part is a freejoint body whose
geoms come from so101.catalog_curved_cells.append_native_catalog_body (all
contype=0; tubes/clipped cells are appearance meshes). A fixed render seed (frame
0) is used for every video frame so sampling noise does not flicker.

usage: render_pile_videos.py OUT_DIR PILE_DIR [PILE_DIR...] [--spp N] [--fps 30]
Pose recording loader: load_recording() (adapt to the data worker's format).
"""
import argparse, hashlib, json, sys, xml.etree.ElementTree as ET
from pathlib import Path
import cv2
import mujoco as mj
import numpy as np
from so101 import pathtrace_recordings as production
from so101.behavior_live_rgb import known_render_profile
from so101.catalog_curved_cells import append_native_catalog_body

DATA = Path("/Library/MgardnerWeb/private/data/lego-robot-data")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def local(recorded):
    prefix = "/mnt/dockyard/lego-robot-data/"
    return DATA/recorded[len(prefix):] if str(recorded).startswith(prefix) else Path(recorded)


def load_recording(pile_dir: Path, pile: dict):
    """Return (times_s[F], poses[F, N, 7] xyz+wxyz). Placeholder until v3 format is known:
    falls back to a 1-frame recording of final_poses_xyzwxyz."""
    rec = pile_dir/"generation-poses.npz"
    if rec.exists():
        z = np.load(rec)
        poses = np.asarray(z["poses_xyzwxyz"], float)
        ids = [str(x) for x in z["part_ids"]]
        if ids != [s["part_id"] for s in pile["plan"]]:
            raise ValueError("recording part_ids do not match the plan order")
        # NaN = not spawned yet: park the body far below the table (invisible).
        unspawned = np.isnan(poses).any(2)
        poses[unspawned] = [0, 0, -10, 1, 0, 0, 0]
        return np.asarray(z["time_s"], float), poses
    rec = pile_dir/"recording.npz"
    if rec.exists():
        z = np.load(rec)
        return np.asarray(z["times_s"], float), np.asarray(z["poses"], float)
    poses = np.asarray(pile["final_poses_xyzwxyz"], dtype=float)[None]
    return np.zeros(1), poses


def resample(times, poses, fps):
    """Nearest recorded frame at each 1/fps sim-time tick (no pose interpolation)."""
    if len(times) == 1:
        return [0]
    ticks = np.arange(times[0], times[-1]+1e-12, 1/fps)
    return [int(np.argmin(np.abs(times-t))) for t in ticks]


def cell_mesh(shape):
    """(vertices, faces) of one catalog cell in the SHAPE-local frame."""
    from scipy.spatial import ConvexHull
    from so101 import catalog_curved_cells as ccc
    from so101.rust_demonstrations import catalog_cell_vertices
    kind = shape["kind"]
    if kind in ("box", "convex_hull"):
        v = catalog_cell_vertices(shape); hull = ConvexHull(v); c = v.mean(0); f = []
        for s in hull.simplices:
            a, b, d = v[s]
            f.append(s if np.cross(b-a, d-a) @ (a-c) >= 0 else s[[0, 2, 1]])
        return v, np.asarray(f)
    if shape.get("end_clip_planes"):
        return ccc.clipped_curved_mesh(shape)
    if kind == "annular_tube":
        return ccc.unclipped_tube_mesh(shape)
    if kind == "cylinder":  # 64-segment closed prism (presentation tessellation)
        outer, _, half = ccc.curved_dimensions(shape); n = ccc.CURVED_SEGMENTS
        a = np.linspace(0, 2*np.pi, n, endpoint=False)
        v = np.concatenate([np.stack([outer*np.cos(a), outer*np.sin(a), np.full(n, z)], 1) for z in (-half, half)] +
                           [[[0, 0, -half], [0, 0, half]]])
        f = []
        for i in range(n):
            j = (i+1) % n
            f += [(i, j, n+j), (i, n+j, n+i), (2*n+1, n+i, n+j), (2*n, j, i)]
        return v, np.asarray(f)
    raise ValueError(f"unsupported explicit catalog cell: {kind}")


PALETTE = [".80 .10 .08 1", ".95 .75 .05 1", ".10 .35 .80 1", ".10 .55 .20 1", ".95 .95 .93 1",
           ".35 .70 .90 1", ".90 .45 .05 1", ".55 .25 .65 1"]


def append_merged_part(world, asset, name, part, rgba=".92 .35 .06 1"):
    """ONE appearance mesh per part (all cells in the part frame), freejoint body.

    Same cell geometry as catalog_curved_cells, but cylinders are 64-segment
    tessellations and cells are merged so the renderer updates one mesh per part.
    """
    from so101.catalog_curved_cells import _rotation
    vs, fs, off = [], [], 0
    for shape in part["shapes"]:
        v, f = cell_mesh(shape)
        v = v @ _rotation(shape["pose"]["quat"]).T + np.asarray(shape["pose"]["xyz"], float)
        vs.append(v); fs.append(f+off); off += len(v)
    V, F = np.concatenate(vs), np.concatenate(fs)
    # Flat shading: unshared vertices per triangle with explicit face normals, so
    # MuJoCo cannot average normals across cells/edges (that produced black edges).
    tri = V[F]                                   # [T, 3, 3]
    normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    keep = np.linalg.norm(normal, axis=1) > 1e-14
    tri, normal = tri[keep], normal[keep]/np.linalg.norm(normal[keep], axis=1, keepdims=True)
    body = ET.SubElement(world, "body", name=name)
    ET.SubElement(body, "freejoint", name=f"{name}_free")
    ET.SubElement(body, "inertial", pos="0 0 0", mass="0.001", diaginertia="1e-8 1e-8 1e-8")
    ET.SubElement(asset, "mesh", name=name, vertex=" ".join(f"{x:.9g}" for x in tri.reshape(-1)),
                  normal=" ".join(f"{x:.6g}" for x in np.repeat(normal, 3, 0).reshape(-1)),
                  face=" ".join(str(i) for i in range(3*len(tri))))
    ET.SubElement(body, "geom", name=f"{name}__appearance", type="mesh", mesh=name, contype="0", conaffinity="0",
                  rgba=rgba, group="2")


def append_static_boxes(world, boxes, rgba=".82 .82 .79 1"):
    """Static (world-fixed) box geoms, e.g. a tray rim. boxes: [{"pos": xyz, "half_size": xyz,
    optional "quat": wxyz, optional "name"}]. Appearance only (contype 0): the physics already
    happened in the recording. Same default material colour as the table plane."""
    for i, b in enumerate(boxes):
        attrs = dict(name=b.get("name", f"static_box_{i}"), type="box",
                     pos=" ".join(f"{float(v):.9g}" for v in b["pos"]),
                     size=" ".join(f"{float(v):.9g}" for v in b["half_size"]),
                     rgba=b.get("rgba", rgba), contype="0", conaffinity="0")
        if "quat" in b:
            attrs["quat"] = " ".join(f"{float(v):.9g}" for v in b["quat"])
        ET.SubElement(world, "geom", **attrs)


def pile_static_boxes(pile):
    """Static boxes declared by the generator in pile.json "static_geometry" (e.g. the v13 tray
    rim). Draw exactly what is listed; non-box entries are rejected rather than silently dropped."""
    out = []
    for g in pile.get("static_geometry") or []:
        if g.get("type") != "box":
            raise ValueError(f"unsupported static_geometry type: {g.get('type')!r}")
        out.append(g)
    return out


TABLE_Z = -0.003
TABLE_HALF_XY = 0.4          # engine table: 800 x 800 mm (v13-rim)
TABLE_SLAB_THICKNESS = 0.025 # presentation only: gives the slab a visible edge
TABLE_LINEAR_RGB = (0.48, 0.46, 0.42)  # pathtrace profile table_linear_rgb


def _srgb(linear):
    return [12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055 for c in linear]


def build_scene(pile, manifests, centre, eye, merge=False, fovy=40., colors=None, static_boxes=()):
    """colors: optional per-plan-instance rgba strings (presentation-only overrides).
    v13-rim piles (non-empty static_geometry) draw the table as the engine's 800x800 mm slab
    (named "table", so it keeps the renderer's table material) on a floor plane of the same
    colour; all other piles keep the original infinite table plane byte-for-byte."""
    root = ET.fromstring('<mujoco model="pile_video"><compiler angle="radian"/><asset/><worldbody/></mujoco>')
    world, asset = root.find("worldbody"), root.find("asset")
    boxes = list(static_boxes) or pile_static_boxes(pile)
    if boxes:
        t = TABLE_SLAB_THICKNESS
        floor_rgba = " ".join(f"{c:.6f}" for c in _srgb(TABLE_LINEAR_RGB)) + " 1"
        ET.SubElement(world, "geom", name="floor", type="plane", size="5 5 .01", pos=f"0 0 {TABLE_Z - t:.6g}",
                      rgba=floor_rgba, contype="0", conaffinity="0")
        ET.SubElement(world, "geom", name="table", type="box", size=f"{TABLE_HALF_XY} {TABLE_HALF_XY} {t / 2:.6g}",
                      pos=f"0 0 {TABLE_Z - t / 2:.6g}", rgba=".82 .82 .79 1", contype="0", conaffinity="0")
    else:
        ET.SubElement(world, "geom", name="table", type="plane", size="5 5 .01", pos="0 0 -0.003", rgba=".82 .82 .79 1",
                      contype="0", conaffinity="0")
    append_static_boxes(world, boxes)
    fwd = (centre-eye)/np.linalg.norm(centre-eye); x = np.cross(fwd, [0, 0, 1.]); x /= np.linalg.norm(x); y = np.cross(-fwd, x)
    ET.SubElement(world, "camera", name="wrist_cam", mode="fixed", pos=" ".join(map(str, eye)),
                  xyaxes=" ".join(map(str, np.r_[x, y])), fovy=f"{fovy:.3f}")
    unsupported = []
    for n, step in enumerate(pile["plan"]):
        part = manifests[step["part_id"]]
        try:
            if merge:
                append_native_catalog_body(world, asset, f"part{n}", part, [0, 0, 0], [1, 0, 0, 0], merge_cells="all")
                for g in world.find(f"body[@name='part{n}']").iter("geom"):
                    g.set("rgba", colors[n] if colors is not None else PALETTE[n % len(PALETTE)])
            else:
                append_native_catalog_body(world, asset, f"part{n}", part, [0, 0, 0], [1, 0, 0, 0])
        except ValueError as error:
            unsupported.append(dict(instance=n, part_id=step["part_id"], error=str(error)))
    return ET.tostring(root, encoding="unicode"), unsupported


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("piles", nargs="+")
    ap.add_argument("--spp", type=int, default=None); ap.add_argument("--fps", type=float, default=30.)
    ap.add_argument("--reuse-meshes", type=int, default=1); ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--merge", type=int, default=1); ap.add_argument("--label", default=None)
    ap.add_argument("--keep-scene-xml", action="store_true")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    profile = known_render_profile()
    if a.spp: profile["samples"] = a.spp
    locators = dict(schema="pile-settling-videos-v1", presentation_only=True, not_for_training=True,
        renderer=dict(class_="so101.pathtrace_recordings.FrameRenderer", variant="metal_ad_rgb",
                      film="320x240", samples=profile["samples"], max_depth=profile["max_depth"],
                      profile="policy profile" + ("" if not a.spp else f" with samples overridden to {a.spp} for presentation")),
        camera_note='fixed overview camera NAMED "wrist_cam" only because FrameRenderer hard-codes it; NOT the robot wrist view',
        geometry="catalog primitive cells via so101.catalog_curved_cells.append_native_catalog_body(merge_cells='all') @ ca3ca8a: one flat-shaded appearance mesh per part; studs 64-segment with radial normals; tubes/clipped cells 64-segment",
        render_acceptance="converged-reference criterion (coordinator #281): equal 64-spp noise MAE vs 2048-spp reference; systematic differences only at edges from the vertex-normal shading fix. See outputs/framerenderer-many-mesh-281/DECISIONS.md",
        known_difference="older per-cell renders (and likely earlier collected images) have darkened edges from MuJoCo-averaged vertex normals",
        videos=[], unsupported=[])
    for pile_dir in map(Path, a.piles):
        # v8 layout: seed_<S>/pile_0001 and seed_<S>/failed_attempt_*; prefix the seed so names are unique.
        stem = (f"{pile_dir.parent.name}_{pile_dir.name}" if pile_dir.parent.name.startswith("seed_")
                else pile_dir.name)
        pile = json.loads((pile_dir/"pile.json").read_bytes())
        manifests = {}
        for step in pile["plan"]:
            pid = step["part_id"]
            if pid in manifests: continue
            path = local(step["manifest"]) if step.get("manifest") else (
                pile_dir.parent/"pieces"/f"{pid}.json" if (pile_dir.parent/"pieces"/f"{pid}.json").exists() else
                local(pile["pile_eligible_list"]["path"]).parent/"manifests"/f"{pid}.json")
            raw = path.read_bytes()
            if step.get("manifest_sha256") and hashlib.sha256(raw).hexdigest() != step["manifest_sha256"]:
                raise ValueError(f"manifest pin mismatch {pid}")
            manifests[pid] = json.loads(raw)
        times, poses = load_recording(pile_dir, pile)
        final = poses[-1]
        centre = np.r_[np.median(final[:, :2], 0), 0.]
        from so101.catalog_curved_cells import _rotation, support_vertices
        world_pts = []
        for st, pose in zip(pile["plan"], final):
            if pose[2] < -1: continue  # parked/unspawned
            R = _rotation(pose[3:])
            for s in manifests[st["part_id"]]["shapes"]:
                local = support_vertices(s) @ _rotation(s["pose"]["quat"]).T + np.asarray(s["pose"]["xyz"], float)
                world_pts.append(local @ R.T + pose[:3])
        world_pts = np.concatenate(world_pts)
        lo, hi = world_pts[:, :2].min(0), world_pts[:, :2].max(0)
        centre = np.r_[(lo+hi)/2, 0.]
        span = max(float(np.max(hi-lo))+0.01, .06)  # exact final part extents (large parts included)
        # Stay below the profile's key area light (rectangle at z=0.65 m), whose
        # unlit back face renders black: widen the field of view instead.
        direction = np.array([0., -1., 1.15])/np.linalg.norm([0., -1., 1.15])
        distance = min(span*1.45, 0.55/direction[2])
        eye = centre + direction*distance
        fovy = min(75., max(40., 2*np.degrees(np.arctan(0.75*span/distance))))
        xml, unsupported = build_scene(pile, manifests, centre, eye, merge=bool(a.merge), fovy=fovy)
        if unsupported:
            locators["unsupported"].append(dict(pile_id=stem, parts=unsupported)); continue
        model = mj.MjModel.from_xml_string(xml); data = mj.MjData(model)
        renderer = production.FrameRenderer(model, profile, variant="metal_ad_rgb", reuse_meshes=bool(a.reuse_meshes))
        frames = resample(times, poses, a.fps)
        if a.max_frames: frames = frames[:a.max_frames]
        import time as _t; t0 = _t.perf_counter()
        video = out/f"{stem}.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"avc1"), a.fps, (320, 240))
        if not writer.isOpened(): raise RuntimeError("H.264 encoder unavailable")
        images = []
        for f in frames:
            data.qpos[:] = poses[f].reshape(-1); mj.mj_kinematics(model, data); mj.mj_camlight(model, data)
            rgb = renderer.render(data, 0)
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)); images.append(f)
            if len(images) % 50 == 1: print(f"  {stem} frame {len(images)}/{len(frames)} {(_t.perf_counter()-t0)/len(images):.2f}s/frame", flush=True)
            if f == frames[0]: cv2.imwrite(str(out/f"{stem}_first.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        writer.release()
        cv2.imwrite(str(out/f"{stem}_settled.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if a.keep_scene_xml:  # large (~100 MB) and regenerable; off by default to bound output size
            (out/f"{stem}.scene.xml").write_text(xml)
        n = len(pile["plan"])
        status = " ".join(str(pile.get(k)) for k in ("status", "acceptance") if pile.get(k))
        label = "pre-tube-contact-fix, provisional; acceptance FAILED (did not settle). " if "FAILED" in status else (status+". " if status else "")
        if a.label: label = a.label.rstrip(". ")+". "
        engine = pile.get("engine"); engine = engine if isinstance(engine, dict) else {}
        caption_engine = f"legophys {engine.get('version', '?')}"
        locators["videos"].append(dict(pile_id=stem, seed_dir=str(pile_dir), piece_count=n, video=str(video), sha256=sha(video),
            frames=len(frames), fps=a.fps, sim_seconds=float(times[-1]-times[0]), status=status,
            recording_sha256=sha(pile_dir/"generation-poses.npz") if (pile_dir/"generation-poses.npz").exists() else None,
            first_png=str(out/f"{stem}_first.png"), settled_png=str(out/f"{stem}_settled.png"),
            caption=(label+f"{stem}: {n} parts, recorded {caption_engine} generation run "
                     f"({float(times[-1]-times[0]):.1f} s sim at {a.fps:g} fps); catalog primitive cells "
                     f"(tubes/clipped cells 64-segment appearance meshes); {profile['samples']} spp; fixed overview camera.")))
        print(stem, "frames", len(frames), flush=True)
    old = out/"locators.json"
    if old.exists():  # Merge: keep other piles' entries, replace re-rendered ones.
        prev = json.loads(old.read_text()); done = {v["pile_id"] for v in locators["videos"]}
        locators["videos"] = [v for v in prev.get("videos", []) if v["pile_id"] not in done]+locators["videos"]
    (out/"locators.json").write_text(json.dumps(locators, indent=1))


if __name__ == "__main__":
    main()
