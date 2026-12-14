"""Render original-vs-solid collision geometry comparisons for the Review page.

Uses matplotlib (no OpenGL needed) so it runs in headless containers.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import mujoco
import numpy as np


def _quat_mat(quat: np.ndarray) -> np.ndarray:
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


def _primitive_triangles(kind: int, size: np.ndarray, inner_radius: float = 0.0, segments: int = 48) -> np.ndarray:
    """Display tessellation (n, 3, 3) of a box, cylinder or hollow tube in its geom frame."""
    if kind == int(mujoco.mjtGeom.mjGEOM_BOX):
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * size
        quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        return np.array([corners[[a, b, c]] for q in quads for a, b, c in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])
    radius, half = size[0], size[1]
    angles = np.linspace(0, 2 * np.pi, segments + 1)
    ring = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    tris = []
    for i in range(segments):
        a, b = ring[i], ring[i + 1]
        for r in (radius, inner_radius) if inner_radius > 0 else (radius,):
            p = [np.r_[r * a, -half], np.r_[r * b, -half], np.r_[r * b, half], np.r_[r * a, half]]
            tris += [[p[0], p[1], p[2]], [p[0], p[2], p[3]]]
        for z in (-half, half):
            if inner_radius > 0:
                p = [np.r_[inner_radius * a, z], np.r_[radius * a, z], np.r_[radius * b, z], np.r_[inner_radius * b, z]]
                tris += [[p[0], p[1], p[2]], [p[0], p[2], p[3]]]
            else:
                tris.append([np.r_[0, 0, z], np.r_[radius * a, z], np.r_[radius * b, z]])
    return np.array(tris)


def body_meshes(model_xml: Path, body: str, group: int) -> list[np.ndarray]:
    """Triangles (n, 3, 3) in body-frame millimetres for each mesh/box/cylinder geom of `body` in `group`.

    A cylinder whose first user value is positive is a hollow tube with that inner radius (legophys convention).
    """
    model = mujoco.MjModel.from_xml_path(str(model_xml))
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    meshes = []
    for g in np.flatnonzero((model.geom_bodyid == body_id) & (model.geom_group == group)):
        kind, mesh = int(model.geom_type[g]), model.geom_dataid[g]
        if kind == int(mujoco.mjtGeom.mjGEOM_MESH) and mesh >= 0:
            verts = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
            faces = model.mesh_face[model.mesh_faceadr[mesh]:model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
            tris = verts[faces]
        elif kind in (int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
            inner = float(model.geom_user[g, 0]) if model.nuser_geom > 0 else 0.0
            tris = _primitive_triangles(kind, model.geom_size[g], inner)
        else:
            continue
        tris = tris @ _quat_mat(model.geom_quat[g]).T + model.geom_pos[g]
        meshes.append(tris * 1000.0)
    return meshes


def _colors(count: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return plt.get_cmap("tab20")(rng.permutation(count) % 20)


def rasterize(meshes, colors, elev, azim, offsets=None, size=560, supersample=2) -> np.ndarray:
    """Orthographic z-buffered RGB render; mplot3d cannot occlude correctly across separate pieces."""
    e, a = np.radians(elev), np.radians(azim)
    toward_camera = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    up = np.cross(toward_camera, right)
    light = toward_camera + 0.6 * up + 0.4 * right
    light /= np.linalg.norm(light)

    tris = np.concatenate([m + (offsets[i] if offsets is not None else 0.0) for i, m in enumerate(meshes)])
    color_index = np.concatenate([np.full(len(m), i) for i, m in enumerate(meshes)])
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    keep = lengths > 1e-12
    tris, color_index = tris[keep], color_index[keep]
    normals = normals[keep] / lengths[keep, None]
    shade = 0.35 + 0.65 * np.abs(normals @ light)
    rgb = np.asarray(colors)[color_index, :3] * shade[:, None]

    screen = np.stack([tris @ right, tris @ up, tris @ toward_camera], axis=-1)
    lo, hi = screen[..., :2].reshape(-1, 2).min(0), screen[..., :2].reshape(-1, 2).max(0)
    pixels = size * supersample
    scale = 0.92 * pixels / (hi - lo).max()
    centre = (lo + hi) / 2
    xy = (screen[..., :2] - centre) * scale + pixels / 2
    xy[..., 1] = pixels - xy[..., 1]
    depth = np.full((pixels, pixels), -np.inf)
    image = np.ones((pixels, pixels, 3))
    for (p0, p1, p2), z, colour in zip(xy, screen[..., 2], rgb):
        x0, y0 = np.floor(np.minimum(np.minimum(p0, p1), p2)).astype(int).clip(0, pixels - 1)
        x1, y1 = np.ceil(np.maximum(np.maximum(p0, p1), p2)).astype(int).clip(0, pixels - 1)
        area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        if abs(area) < 1e-9:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w1 = ((gx - p0[0]) * (p2[1] - p0[1]) - (gy - p0[1]) * (p2[0] - p0[0])) / area
        w2 = ((p1[0] - p0[0]) * (gy - p0[1]) - (p1[1] - p0[1]) * (gx - p0[0])) / area
        w0 = 1 - w1 - w2
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not inside.any():
            continue
        zz = w0 * z[0] + w1 * z[1] + w2 * z[2]
        region = depth[y0:y1 + 1, x0:x1 + 1]
        closer = inside & (zz > region)
        region[closer] = zz[closer]
        image[y0:y1 + 1, x0:x1 + 1][closer] = colour
    # Darken depth discontinuities so adjacent pieces stay distinguishable.
    finite = np.where(np.isfinite(depth), depth, depth[np.isfinite(depth)].min() - 1 if np.isfinite(depth).any() else 0)
    jump = np.zeros_like(finite, dtype=bool)
    jump[:, 1:] |= np.abs(np.diff(finite, axis=1)) > 0.3
    jump[1:, :] |= np.abs(np.diff(finite, axis=0)) > 0.3
    image[jump] *= 0.35
    return image.reshape(size, supersample, size, supersample, 3).mean(axis=(1, 3))


def _draw(ax, meshes, colors, elev, azim, offsets=None):
    ax.imshow(rasterize(meshes, colors, elev, azim, offsets))
    ax.set_axis_off()


def section_segments(meshes: list[np.ndarray], z: float) -> list[np.ndarray]:
    """Line segments where triangles cross the plane z (mm)."""
    segments = []
    for tris in meshes:
        d = tris[:, :, 2] - z
        for tri, dist in zip(tris, d):
            points = []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                if (dist[a] < 0) != (dist[b] < 0):
                    t = dist[a] / (dist[a] - dist[b])
                    points.append(tri[a, :2] + t * (tri[b, :2] - tri[a, :2]))
            if len(points) == 2:
                segments.append(np.array(points))
    return segments


def render(before_xml: Path, after_xml: Path, body: str, out: Path, *,
           part: str = "3001 (2x4 brick)", primitives_xml: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    visual = body_meshes(after_xml, body, 2)
    original = body_meshes(before_xml, body, 3)
    solid = body_meshes(after_xml, body, 3)
    primitives = body_meshes(primitives_xml, body, 3) if primitives_xml else None
    final, final_name = (primitives, "Native primitive") if primitives else (solid, "Solid")
    views = [("top", 30, -60), ("underside", -35, -60)]
    images = []

    rows = [("Visual mesh (what is rendered)", visual, np.tile([[.75, .75, .75, 1]], (len(visual), 1))),
            (f"Original collision: {len(original)} thin plates", original, _colors(len(original))),
            (f"Solid collision: {len(solid)} convex solids", solid, _colors(len(solid)))]
    if primitives:
        rows.append((f"Native primitives: {len(primitives)} boxes/cylinders/tubes", primitives,
                     _colors(len(primitives))))
    fig = plt.figure(figsize=(15, 10 * len(rows) / 3), dpi=110)
    for r, (title, meshes, colors) in enumerate(rows):
        for c, (name, elev, azim) in enumerate(views):
            ax = fig.add_subplot(len(rows), 2, r * 2 + c + 1)
            _draw(ax, meshes, colors, elev, azim)
            ax.set_title(f"{title} — {name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "views.png", bbox_inches="tight")
    plt.close(fig)
    images.append({"file": "views.png", "caption": "Each collision piece in its own colour, from above and below."})

    centre = np.concatenate([m.reshape(-1, 3) for m in final]).mean(0)
    offsets = [(m.reshape(-1, 3).mean(0) - centre) * 0.9 for m in final]
    fig = plt.figure(figsize=(14, 7), dpi=110)
    for c, (name, elev, azim) in enumerate(views):
        ax = fig.add_subplot(1, 2, c + 1)
        _draw(ax, final, _colors(len(final)), elev, azim, offsets)
        ax.set_title(f"{final_name} pieces pulled apart — {name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "exploded.png", bbox_inches="tight")
    plt.close(fig)
    images.append({"file": "exploded.png",
                   "caption": f"{final_name} pieces pushed apart to show how the brick is divided."})

    zs = np.concatenate([m[:, :, 2].ravel() for m in visual])
    lo, hi = zs.min(), zs.max()
    heights = [lo + f * (hi - lo) for f in (0.05, 0.3, 0.6, 0.85, 0.95)]
    fig, axes = plt.subplots(1, len(heights), figsize=(4 * len(heights), 4.4), dpi=110)
    for ax, z in zip(axes, heights):
        for seg in section_segments(final, z):
            ax.plot(seg[:, 0], seg[:, 1], color="tab:blue", lw=1.6)
        for seg in section_segments(visual, z):
            ax.plot(seg[:, 0], seg[:, 1], color="black", lw=0.7)
        ax.set_aspect("equal")
        ax.set_title(f"z = {z:.1f} mm", fontsize=10)
        ax.tick_params(labelsize=7)
    fig.suptitle(f"Horizontal cross-sections: black = true part surface, blue = {final_name.lower()} collision pieces",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "sections.png", bbox_inches="tight")
    plt.close(fig)
    images.append({"file": "sections.png",
                   "caption": "Blue outlines should trace the black surface; holes inside tubes and the hollow underside must stay open."})

    manifest = {"part": part, "body": body, "original_geoms": len(original), "solid_geoms": len(solid),
                "before_model": str(before_xml), "after_model": str(after_xml),
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "images": images}
    if primitives:
        manifest.update(primitive_geoms=len(primitives), primitives_model=str(primitives_xml))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--body", default="object_00000")
    parser.add_argument("--review-root", type=Path, required=True)
    parser.add_argument("--part-id")
    parser.add_argument("--part-label")
    parser.add_argument("--primitives", type=Path, help="Optional model whose group-3 geoms are native primitives")
    args = parser.parse_args()
    if args.part_id and (Path(args.part_id).name != args.part_id or args.part_id in (".", "..")):
        parser.error("Part id must be one path component")
    output = args.review_root / "geometry"
    if args.part_id:
        output /= args.part_id
    render(args.before, args.after, args.body, output,
           part=args.part_label or args.part_id or "3001 (2x4 brick)", primitives_xml=args.primitives)


if __name__ == "__main__":
    main()
