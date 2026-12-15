"""Showcase render of a recorded pile (presentation only, never training data).

Renders the full generation+settle recording at a larger film size (default 1280x720,
512 spp, same production FrameRenderer / metal_ad_rgb / catalog_curved_cells scene as
render_pile_videos.py), then a slow 360-degree orbit of the settled pile. The orbit
moves the scene camera between frames (FrameRenderer reads the camera pose from MuJoCo
each frame), so it costs nothing extra beyond the frames themselves.

usage: render_pile_showcase.py OUT_DIR PILE_DIR [...] --label TEXT [--width 1280 --height 720
       --spp 512 --fps 30 --orbit-seconds 10]
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np


def orbit_eyes(centre, eye, n):
    """n camera positions on a horizontal circle about centre's vertical axis, starting at
    eye, same radius and height (one full turn, last frame not repeating the first)."""
    centre, eye = np.asarray(centre, float), np.asarray(eye, float)
    rel = eye - centre
    angles = 2 * np.pi * np.arange(n) / n
    c, s = np.cos(angles), np.sin(angles)
    x = rel[0] * c - rel[1] * s
    y = rel[0] * s + rel[1] * c
    return centre + np.stack([x, y, np.full(n, rel[2])], 1)


def look_at_quat(eye, centre):
    """MuJoCo camera quaternion (wxyz) looking from eye to centre with world +z up
    (camera looks along its -z axis, +y up), matching build_scene's xyaxes."""
    fwd = (np.asarray(centre, float) - eye); fwd /= np.linalg.norm(fwd)
    x = np.cross(fwd, [0, 0, 1.]); x /= np.linalg.norm(x)
    y = np.cross(-fwd, x)
    R = np.stack([x, y, -fwd], 1)                                   # columns = camera axes in world
    import mujoco                                                   # robust for all angles (incl. ~180 deg)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    return q


def _rpv():
    path = Path(__file__).resolve().parent / "render_pile_videos.py"
    spec = importlib.util.spec_from_file_location("render_pile_videos", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["render_pile_videos"] = mod
    spec.loader.exec_module(mod)
    return mod


def _manifests(rpv, pile_dir, pile):
    out = {}
    for step in pile["plan"]:
        pid = step["part_id"]
        if pid in out:
            continue
        path = rpv.local(step["manifest"]) if step.get("manifest") else (
            pile_dir.parent / "pieces" / f"{pid}.json" if (pile_dir.parent / "pieces" / f"{pid}.json").exists() else
            rpv.local(pile["pile_eligible_list"]["path"]).parent / "manifests" / f"{pid}.json")
        out[pid] = json.loads(path.read_bytes())
    return out


class _FilmSizeMitsuba:
    """Forwards to the mitsuba module but resizes the sensor film in load_dict. Lets the showcase
    use the unchanged production FrameRenderer (whose film is fixed at the policy's 320x240) at a
    presentation resolution, without touching the pinned training renderer."""

    def __init__(self, mi, width, height):
        self._mi, self._w, self._h = mi, width, height

    def __getattr__(self, name):
        return getattr(self._mi, name)

    def load_dict(self, d, *args, **kwargs):
        film = d.get("sensor", {}).get("film") if isinstance(d, dict) else None
        if isinstance(film, dict):
            d = {**d, "sensor": {**d["sensor"], "film": {**film, "width": self._w, "height": self._h}}}
        return self._mi.load_dict(d, *args, **kwargs)


def render(rpv, pile_dir: Path, out: Path, profile, label, fps, orbit_seconds):
    import cv2
    import mujoco as mj
    from so101 import pathtrace_recordings as production
    from so101.catalog_curved_cells import _rotation, support_vertices
    pile = json.loads((pile_dir / "pile.json").read_bytes())
    manifests = _manifests(rpv, pile_dir, pile)
    times, poses = rpv.load_recording(pile_dir, pile)
    final = poses[-1]
    pts = np.concatenate([
        np.concatenate([support_vertices(s) @ _rotation(s["pose"]["quat"]).T + np.asarray(s["pose"]["xyz"], float)
                        for s in manifests[st["part_id"]]["shapes"]]) @ _rotation(pose[3:]).T + pose[:3]
        for st, pose in zip(pile["plan"], final) if pose[2] > -1])
    lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
    centre = np.r_[(lo + hi) / 2, 0.]
    span = max(float(np.max(hi - lo)) + 0.01, .06)
    direction = np.array([0., -1., 1.15]) / np.linalg.norm([0., -1., 1.15])
    distance = min(span * 1.25, 0.55 / direction[2])                 # below the key light, as in pile videos
    eye = centre + direction * distance
    fovy = min(70., max(30., 2 * np.degrees(np.arctan(0.62 * span / distance))))
    xml, unsupported = rpv.build_scene(pile, manifests, centre, eye, merge=True, fovy=fovy)
    if unsupported:
        raise ValueError(f"unsupported parts: {unsupported}")
    model = mj.MjModel.from_xml_string(xml); data = mj.MjData(model)
    cam = model.camera("wrist_cam").id
    r = production.FrameRenderer(model, profile, variant="metal_ad_rgb", reuse_meshes=True)
    W, H = profile["width"], profile["height"]
    r.mi = _FilmSizeMitsuba(r.mi, W, H)
    name = f"{pile_dir.parent.name}_{pile_dir.name}" if pile_dir.parent.name.startswith("seed_") else pile_dir.name
    video = out / f"{name}_showcase.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"avc1"), fps, (W, H))
    if not w.isOpened():
        raise RuntimeError("H.264 encoder unavailable")
    caption = f"{label} | {name}: {len(pile['plan'])} parts | presentation only"
    header = (label, f"{name}: {len(pile['plan'])} parts | presentation only, not training data")

    def shot(pose, overlay):
        data.qpos[:] = pose.reshape(-1); mj.mj_kinematics(model, data); mj.mj_camlight(model, data)
        img = cv2.cvtColor(r.render(data, 0), cv2.COLOR_RGB2BGR)
        if img.shape[:2] != (H, W):
            raise RuntimeError(f"renderer returned {img.shape[:2]}, expected {(H, W)}")
        for y, text in ((24, header[0]), (50, header[1]), (H - 14, overlay)):
            cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    t0 = time.perf_counter()
    frames = rpv.resample(times, poses, fps)
    for k, i in enumerate(frames):
        w.write(shot(poses[i], f"generation + settle  t={times[i]:.2f} s"))
        if k % 100 == 0:
            print(f"  {name} {k}/{len(frames)} {(time.perf_counter() - t0) / (k + 1):.2f}s/frame", flush=True)
    settled = shot(final, "settled")
    cv2.imwrite(str(out / f"{name}_settled.png"), settled)
    n_orbit = int(round(orbit_seconds * fps))
    for k, e in enumerate(orbit_eyes(centre, eye, n_orbit)):
        model.cam_pos[cam] = e
        model.cam_quat[cam] = look_at_quat(e, centre)
        w.write(shot(final, f"settled pile, orbit {360 * k / n_orbit:.0f} deg"))
    w.release()
    return dict(pile_id=name, piece_count=len(pile["plan"]), video=str(video),
                sha256=hashlib.sha256(video.read_bytes()).hexdigest(), size_bytes=video.stat().st_size,
                film=f"{W}x{H}", samples=profile["samples"], fps=fps, recording_frames=len(frames),
                orbit_frames=n_orbit, sim_seconds=float(times[-1] - times[0]), caption=caption,
                settled_png=str(out / f"{name}_settled.png"), seconds_to_render=round(time.perf_counter() - t0, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("piles", nargs="+", type=Path)
    ap.add_argument("--label", required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--spp", type=int, default=512)
    ap.add_argument("--fps", type=float, default=30.)
    ap.add_argument("--orbit-seconds", type=float, default=10.)
    a = ap.parse_args()
    rpv = _rpv()
    from so101.behavior_live_rgb import known_render_profile
    profile = dict(known_render_profile(), width=a.width, height=a.height, samples=a.spp)
    a.out.mkdir(parents=True, exist_ok=True)
    loc_path = a.out / "locators.json"
    loc = json.loads(loc_path.read_text()) if loc_path.exists() else dict(
        schema="pile-showcase-v1", presentation_only=True, not_for_training=True, videos=[])
    for pile_dir in a.piles:
        entry = render(rpv, pile_dir, a.out, profile, a.label, a.fps, a.orbit_seconds)
        loc["videos"] = [v for v in loc["videos"] if v["pile_id"] != entry["pile_id"]] + [entry]
        loc_path.write_text(json.dumps(loc, indent=1))
        print(entry["pile_id"], entry["size_bytes"], "bytes", entry["seconds_to_render"], "s", flush=True)


if __name__ == "__main__":
    main()
