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


def body_meshes(model_xml: Path, body: str, group: int) -> list[np.ndarray]:
    """Triangles (n, 3, 3) in body-frame millimetres for each mesh geom of `body` in `group`."""
    model = mujoco.MjModel.from_xml_path(str(model_xml))
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    meshes = []
    for g in np.flatnonzero((model.geom_bodyid == body_id) & (model.geom_group == group)):
        mesh = model.geom_dataid[g]
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or mesh < 0:
            continue
        verts = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        faces = model.mesh_face[model.mesh_faceadr[mesh]:model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
        verts = verts @ _quat_mat(model.geom_quat[g]).T + model.geom_pos[g]
        meshes.append(verts[faces] * 1000.0)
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
           part: str = "3001 (2x4 brick)") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    visual = body_meshes(after_xml, body, 2)
    original = body_meshes(before_xml, body, 3)
    solid = body_meshes(after_xml, body, 3)
    views = [("top", 30, -60), ("underside", -35, -60)]
    images = []

    fig = plt.figure(figsize=(15, 10), dpi=110)
    rows = [("Visual mesh (what is rendered)", visual, np.tile([[.75, .75, .75, 1]], (len(visual), 1))),
            (f"Original collision: {len(original)} thin plates", original, _colors(len(original))),
            (f"Solid collision: {len(solid)} convex solids", solid, _colors(len(solid)))]
    for r, (title, meshes, colors) in enumerate(rows):
        for c, (name, elev, azim) in enumerate(views):
            ax = fig.add_subplot(3, 2, r * 2 + c + 1)
            _draw(ax, meshes, colors, elev, azim)
            ax.set_title(f"{title} — {name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "views.png", bbox_inches="tight")
    plt.close(fig)
    images.append({"file": "views.png", "caption": "Each collision piece in its own colour, from above and below."})

    centre = np.concatenate([m.reshape(-1, 3) for m in solid]).mean(0)
    offsets = [(m.reshape(-1, 3).mean(0) - centre) * 0.9 for m in solid]
    fig = plt.figure(figsize=(14, 7), dpi=110)
    for c, (name, elev, azim) in enumerate(views):
        ax = fig.add_subplot(1, 2, c + 1)
        _draw(ax, solid, _colors(len(solid)), elev, azim, offsets)
        ax.set_title(f"Solid pieces pulled apart — {name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "exploded.png", bbox_inches="tight")
    plt.close(fig)
    images.append({"file": "exploded.png", "caption": "Solid pieces pushed apart to show how the brick is divided."})

    zs = np.concatenate([m[:, :, 2].ravel() for m in visual])
    lo, hi = zs.min(), zs.max()
    heights = [lo + f * (hi - lo) for f in (0.05, 0.3, 0.6, 0.85, 0.95)]
    fig, axes = plt.subplots(1, len(heights), figsize=(4 * len(heights), 4.4), dpi=110)
    for ax, z in zip(axes, heights):
        for seg in section_segments(solid, z):
            ax.plot(seg[:, 0], seg[:, 1], color="tab:blue", lw=1.6)
        for seg in section_segments(visual, z):
            ax.plot(seg[:, 0], seg[:, 1], color="black", lw=0.7)
        ax.set_aspect("equal")
        ax.set_title(f"z = {z:.1f} mm", fontsize=10)
        ax.tick_params(labelsize=7)
    fig.suptitle("Horizontal cross-sections: black = true part surface, blue = solid collision pieces", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "sections.png", bbox_inches="tight")
    plt.close(fig)
    images.append({"file": "sections.png",
                   "caption": "Blue outlines should trace the black surface; holes inside tubes and the hollow underside must stay open."})

    manifest = {"part": part, "body": body, "original_geoms": len(original), "solid_geoms": len(solid),
                "before_model": str(before_xml), "after_model": str(after_xml),
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "images": images}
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
    args = parser.parse_args()
    if args.part_id and (Path(args.part_id).name != args.part_id or args.part_id in (".", "..")):
        parser.error("Part id must be one path component")
    output = args.review_root / "geometry"
    if args.part_id:
        output /= args.part_id
    render(args.before, args.after, args.body, output,
           part=args.part_label or args.part_id or "3001 (2x4 brick)")


if __name__ == "__main__":
    main()
