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
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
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


def _draw(ax, meshes, colors, offsets=None, alpha=1.0, edge=0.15):
    for i, tris in enumerate(meshes):
        shift = offsets[i] if offsets is not None else 0.0
        ax.add_collection3d(Poly3DCollection(tris + shift, facecolor=colors[i], edgecolor=(0, 0, 0, edge),
                                             linewidths=0.2, alpha=alpha))


def _frame(ax, meshes, elev, azim, offsets=None):
    pts = np.concatenate([m.reshape(-1, 3) + (offsets[i] if offsets is not None else 0) for i, m in enumerate(meshes)])
    lo, hi = pts.min(0), pts.max(0)
    centre, span = (lo + hi) / 2, (hi - lo).max() / 2
    for setter, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), centre):
        setter(c - span, c + span)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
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


def render(before_xml: Path, after_xml: Path, body: str, out: Path) -> dict:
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
            ax = fig.add_subplot(3, 2, r * 2 + c + 1, projection="3d")
            _draw(ax, meshes, colors)
            _frame(ax, meshes, elev, azim)
            ax.set_title(f"{title} — {name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "views.png", bbox_inches="tight")
    plt.close(fig)
    images.append({"file": "views.png", "caption": "Each collision piece in its own colour, from above and below."})

    centre = np.concatenate([m.reshape(-1, 3) for m in solid]).mean(0)
    offsets = [(m.reshape(-1, 3).mean(0) - centre) * 0.9 for m in solid]
    fig = plt.figure(figsize=(14, 7), dpi=110)
    for c, (name, elev, azim) in enumerate(views):
        ax = fig.add_subplot(1, 2, c + 1, projection="3d")
        _draw(ax, solid, _colors(len(solid)), offsets)
        _frame(ax, solid, elev, azim, offsets)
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

    manifest = {"part": "3001 (2x4 brick)", "body": body, "original_geoms": len(original), "solid_geoms": len(solid),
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
    args = parser.parse_args()
    render(args.before, args.after, args.body, args.review_root / "geometry")


if __name__ == "__main__":
    main()
