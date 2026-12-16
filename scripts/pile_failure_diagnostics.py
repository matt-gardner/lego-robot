"""Failure diagnostics for pile generation runs (presentation only, never training data).

For each FAILED pile (failed_attempt_* directory with generation-poses.npz):
  1. Per-part motion over the settlement window, from the recording's time_s and
     poses (never frame index x 1/fps): path length, envelope (max distance from
     the window-start position), peak linear/angular speed, and onset (end of
     the part's last rest interval). Recorded at ~30 Hz, so path/speed are lower
     bounds: the gate's own worst_path_m/worst_envelope_m (1 kHz ticks) are
     reported alongside.
  2. A close-up camera aimed at the gate's worst mover: a real-time clip of the
     last seconds and a slow-motion clip of every recorded frame in the window.
  3. An overview frame with parts recoloured by window envelope, with a legend
     and numbered labels on the top movers (recolouring is presentation only).
  4. note.md + metrics.json per pile.
Render settings are the same as the pile videos (production FrameRenderer,
metal_ad_rgb, policy profile with 512 spp).

usage: pile_failure_diagnostics.py OUT_DIR FAILED_PILE_DIR [...] [--spp 512] [--top 3]
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

REST_SECONDS = 0.5


# ---------- pure metrics (tested) ----------

def window_bounds(pile: dict, times: np.ndarray):
    """Settlement window [t0, t1] in sim seconds from the gate's own ticks."""
    s = pile.get("settlement", {})
    dt = float(s.get("dt", pile.get("dt_s", 0.002)))
    if "start_tick" in s and "end_tick" in s:
        return s["start_tick"] * dt, s["end_tick"] * dt
    t1 = float(times[-1])
    return t1 - float(s.get("window_s", 1.0)), t1


def _angle(q0, q1):
    """Rotation angle (rad) between unit quaternions wxyz, per row."""
    d = np.abs(np.sum(q0 * q1, axis=-1)).clip(0, 1)
    return 2 * np.arccos(d)


def motion_metrics(times, poses, t0, t1, rest_threshold_m):
    """Per-body metrics over recorded frames with t0 <= t <= t1 (inclusive)."""
    times = np.asarray(times, float)
    poses = np.asarray(poses, float)
    w = np.nonzero((times >= t0 - 1e-9) & (times <= t1 + 1e-9))[0]
    if len(w) < 2:
        raise ValueError("fewer than 2 recorded frames in the settlement window")
    x, q, t = poses[w, :, :3], poses[w, :, 3:], times[w]
    step = np.linalg.norm(np.diff(x, axis=0), axis=2)                 # [F-1, N]
    dt = np.diff(t)[:, None]
    ang = _angle(q[:-1], q[1:])
    return {
        "frames": len(w), "t0": float(t[0]), "t1": float(t[-1]),
        "path_m": step.sum(0),
        "envelope_m": np.linalg.norm(x - x[0], axis=2).max(0),
        "peak_speed_mps": (step / dt).max(0),
        "peak_ang_speed_rps": (ang / dt).max(0),
        "onset_s": np.array([onset_time(times, poses[:, b, :3], rest_threshold_m) for b in range(poses.shape[1])]),
    }


def onset_time(times, xyz, rest_threshold_m, rest_seconds=REST_SECONDS):
    """End time of the body's last interval of >= rest_seconds whose path stays below
    rest_threshold_m * rest_seconds (the gate's rate). Returns the first valid
    recorded time if the body never rests; NaN if it rests through the end."""
    times = np.asarray(times, float)
    xyz = np.asarray(xyz, float)
    valid = np.isfinite(xyz).all(1) & (xyz[:, 2] > -1)              # spawned, not parked
    if not valid.any():
        return float("nan")
    first = int(np.argmax(valid))
    t, x = times[first:], xyz[first:]
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    limit = rest_threshold_m * rest_seconds
    j = len(t) - 1
    # Rest through the end -> no onset.
    i_end = np.searchsorted(t, t[-1] - rest_seconds, side="right") - 1
    if i_end >= 0 and cum[-1] - cum[max(i_end, 0)] < limit:
        return float("nan")
    for k in range(j, -1, -1):                                       # latest rest interval ending at k
        i = np.searchsorted(t, t[k] - rest_seconds, side="right") - 1
        if i < 0:
            break
        if cum[k] - cum[i] < limit:
            return float(t[k])
    return float(t[0])


def off_table_time(times, xyz, table_z=-0.003, below_m=0.05):
    """First recorded time the body is more than below_m under the table surface (it left the
    table and is falling; there is no floor). None if it never does. Unspawned frames (z<-1 parked
    or NaN) before the body first appears are ignored."""
    times = np.asarray(times, float)
    z = np.asarray(xyz, float)[:, 2]
    valid = np.isfinite(z)
    spawned = np.nonzero(valid & (z > -1))[0]
    if not len(spawned):
        return None
    after = np.arange(len(z)) >= spawned[0]
    hit = np.nonzero(after & valid & (z < table_z - below_m))[0]
    return float(times[hit[0]]) if len(hit) else None


def rank_movers(metrics, gate_worst=None, top=3):
    """Gate's worst first (authoritative), then by recorded path."""
    order = [int(i) for i in np.argsort(-metrics["path_m"])]
    if gate_worst is not None:
        order = [int(gate_worst)] + [i for i in order if i != int(gate_worst)]
    return order[:top]


def heat_rgba(envelope_m, floor_m, top_m=None):
    """Per-part rgba strings: grey below floor (gate tolerance), else log-scaled
    blue -> yellow -> red. Returns (rgba list, top_m used)."""
    env = np.asarray(envelope_m, float)
    top = float(top_m if top_m is not None else max(env.max(), floor_m * 10))
    out = []
    for e in env:
        if not np.isfinite(e) or e < floor_m:
            out.append(".62 .62 .62 1")
            continue
        u = float(np.clip(math.log(e / floor_m) / math.log(top / floor_m), 0, 1))
        out.append(" ".join(f"{c:.3f}" for c in _ramp(u)) + " 1")
    return out, top


def _ramp(u):
    """blue (0) -> yellow (0.5) -> red (1)."""
    if u < .5:
        a = u / .5
        return (.10 + .85 * a, .30 + .55 * a, .85 - .75 * a)
    a = (u - .5) / .5
    return (.95, .85 - .75 * a, .10)


def project(point, eye, centre, fovy_deg, width=320, height=240):
    """Pixel (x, y) of a world point for the scene camera built by build_scene."""
    fwd = (centre - eye) / np.linalg.norm(centre - eye)
    x = np.cross(fwd, [0, 0, 1.]); x /= np.linalg.norm(x)
    y = np.cross(-fwd, x)
    v = np.asarray(point, float) - eye
    depth = v @ fwd
    if depth <= 0:
        return None
    f = (height / 2) / math.tan(math.radians(fovy_deg) / 2)
    return (width / 2 + f * (v @ x) / depth, height / 2 - f * (v @ y) / depth)


# ---------- rendering ----------

def _load_renderer_module():
    import importlib.util
    path = Path(__file__).resolve().parent / "render_pile_videos.py"
    spec = importlib.util.spec_from_file_location("render_pile_videos", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["render_pile_videos"] = mod
    spec.loader.exec_module(mod)
    return mod


def _extents(rpv, pile, manifests, final):
    from so101.catalog_curved_cells import _rotation, support_vertices
    pts, radius = [], []
    for st, pose in zip(pile["plan"], final):
        local = np.concatenate([support_vertices(s) @ _rotation(s["pose"]["quat"]).T + np.asarray(s["pose"]["xyz"], float)
                                for s in manifests[st["part_id"]]["shapes"]])
        radius.append(float(np.linalg.norm(local, axis=1).max()))
        if pose[2] > -1:
            pts.append(local @ _rotation(pose[3:]).T + pose[:3])
    return np.concatenate(pts), np.asarray(radius)


DIRECTION = np.array([0., -1., 1.15]) / np.linalg.norm([0., -1., 1.15])


def overview_camera(world_pts):
    lo, hi = world_pts[:, :2].min(0), world_pts[:, :2].max(0)
    centre = np.r_[(lo + hi) / 2, 0.]
    span = max(float(np.max(hi - lo)) + 0.01, .06)
    distance = min(span * 1.45, 0.55 / DIRECTION[2])
    fovy = min(75., max(40., 2 * np.degrees(np.arctan(0.75 * span / distance))))
    return centre, centre + DIRECTION * distance, fovy


def closeup_camera(target, radius):
    distance = max(0.12, 8 * radius)
    return np.asarray(target, float), np.asarray(target, float) + DIRECTION * distance, 40.


def occluders(positions, target, eye, radii, target_index, margin=0.004):
    """Indices of parts whose bounding sphere crosses the eye->target sight line
    (between eye and target), excluding the target. Presentation only: these are
    hidden in close-ups so a buried mover is visible."""
    positions = np.asarray(positions, float)
    d = np.asarray(target, float) - eye
    length = np.linalg.norm(d); d = d / length
    rel = positions - eye
    along = rel @ d
    perp = np.linalg.norm(rel - np.outer(along, d), axis=1)
    hit = (along > 0) & (along < length) & (perp < np.asarray(radii) + margin)
    hit[target_index] = False
    return [int(i) for i in np.nonzero(hit)[0]]


def _annotate(img, text, y=14):
    import cv2
    cv2.putText(img, text, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _legend(height, floor_m, top_m):
    import cv2
    w = 120
    panel = np.full((height, w, 3), 245, np.uint8)
    y0, y1 = 30, height - 40
    for y in range(y0, y1):
        u = 1 - (y - y0) / (y1 - y0)
        r, g, b = _ramp(u)
        panel[y, 10:28] = (int(b * 255), int(g * 255), int(r * 255))
    for u in (0, .5, 1):
        val = floor_m * (top_m / floor_m) ** u
        y = int(y1 - u * (y1 - y0))
        cv2.putText(panel, f"{val*1e3:.2g} mm", (32, y + 4), cv2.FONT_HERSHEY_SIMPLEX, .35, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(panel, "moved in window", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .33, (0, 0, 0), 1, cv2.LINE_AA)
    panel[height - 30:height - 16, 10:28] = 158
    cv2.putText(panel, f"< {floor_m*1e3:.2g} mm", (32, height - 19), cv2.FONT_HERSHEY_SIMPLEX, .35, (0, 0, 0), 1,
                cv2.LINE_AA)
    return panel


def diagnose(rpv, pile_dir: Path, out: Path, profile, top=3):
    import cv2
    import mujoco as mj
    from so101 import pathtrace_recordings as production
    pile = json.loads((pile_dir / "pile.json").read_bytes())
    manifests = {}
    for step in pile["plan"]:
        pid = step["part_id"]
        if pid in manifests:
            continue
        path = rpv.local(step["manifest"]) if step.get("manifest") else (
            pile_dir.parent / "pieces" / f"{pid}.json" if (pile_dir.parent / "pieces" / f"{pid}.json").exists() else
            rpv.local(pile["pile_eligible_list"]["path"]).parent / "manifests" / f"{pid}.json")
        manifests[pid] = json.loads(path.read_bytes())
    times, poses = rpv.load_recording(pile_dir, pile)
    s = pile.get("settlement", {})
    t0, t1 = window_bounds(pile, times)
    gate_rate = float(s.get("max_motion_m", 1e-4)) / max(float(s.get("window_s", 1.0)), 1e-9)
    m = motion_metrics(times, poses, t0, t1, gate_rate)
    worst = rank_movers(m, s.get("worst_path_index"), top)
    final = poses[-1]
    world_pts, radius = _extents(rpv, pile, manifests, final)
    out.mkdir(parents=True, exist_ok=True)

    def renderer_for(xml):
        model = mj.MjModel.from_xml_string(xml)
        return model, mj.MjData(model), production.FrameRenderer(model, profile, variant="metal_ad_rgb", reuse_meshes=True)

    PARKED = np.array([0, 0, -10, 1, 0, 0, 0.])

    def frame(model, data, r, pose, hide=()):
        pose = pose.copy(); pose[list(hide)] = PARKED
        data.qpos[:] = pose.reshape(-1); mj.mj_kinematics(model, data); mj.mj_camlight(model, data)
        return cv2.cvtColor(r.render(data, 0), cv2.COLOR_RGB2BGR)

    # Close-up on the gate's worst mover: target red, others grey, sight-line occluders hidden.
    b = worst[0]
    target = poses[np.searchsorted(times, t0), b, :3]
    centre, eye, fovy = closeup_camera(target, radius[b])
    hidden = occluders(poses[np.searchsorted(times, t0), :, :3], target, eye, radius, b)
    colors = [".93 .10 .10 1" if i == b else ".78 .78 .76 1" for i in range(len(pile["plan"]))]
    xml, unsupported = rpv.build_scene(pile, manifests, centre, eye, merge=True, fovy=fovy, colors=colors)
    if unsupported:
        raise ValueError(f"unsupported parts: {unsupported}")
    model, data, r = renderer_for(xml)
    pid = pile["plan"][b]["part_id"]
    videos = {}
    for name, idx, fps, label in (
            ("closeup.mp4", rpv.resample(times[times >= t0 - 3], poses[times >= t0 - 3], 30.), 30., "real time"),
            ("closeup_slowmo.mp4", list(np.nonzero(times >= t0 - 0.25)[0]), 6., "slow-mo x5")):
        if name == "closeup.mp4":
            base = int(np.nonzero(times >= t0 - 3)[0][0]); idx = [base + i for i in idx]
        w = cv2.VideoWriter(str(out / name), cv2.VideoWriter_fourcc(*"avc1"), fps, (320, 240))
        for i in idx:
            img = frame(model, data, r, poses[i], hidden)
            in_win = t0 - 1e-9 <= times[i] <= t1 + 1e-9
            _annotate(img, f"t={times[i]:.3f}s {'IN GATE WINDOW' if in_win else ''}")
            _annotate(img, f"red=#{b} {pid}  {label}", 216)
            _annotate(img, f"{len(hidden)} occluding parts hidden; recoloured", 232)
            w.write(img)
        w.release()
        videos[name] = len(idx)

    # Overview recoloured by window envelope.
    floor = float(s.get("max_motion_m", 1e-4))
    rgba, top_m = heat_rgba(m["envelope_m"], floor)
    centre, eye, fovy = overview_camera(world_pts)
    xml, _ = rpv.build_scene(pile, manifests, centre, eye, merge=True, fovy=fovy, colors=rgba)
    model, data, r = renderer_for(xml)
    still = [i for i in range(len(pile["plan"])) if not m["envelope_m"][i] >= floor]
    panels = []
    for hide, title in (((), "all parts"), (still, "moving parts only")):
        img = frame(model, data, r, final, hide)
        for rank, bi in enumerate(worst, 1):
            p = project(poses[-1, bi, :3], eye, centre, fovy)
            if p:
                px, py = int(p[0]), int(p[1])
                cv2.circle(img, (px, py), 11, (255, 255, 255), 1, cv2.LINE_AA)
                lx, ly = px + 14, py - 14 + 12 * (rank - 1)      # offset labels so close movers stay readable
                cv2.line(img, (px + 8, py - 8), (lx - 2, ly - 4), (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(img, str(rank), (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, str(rank), (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA)
        _annotate(img, f"{title}; colour = moved {t0:.1f}-{t1:.1f}s")
        _annotate(img, "PRESENTATION ONLY - not training data", 232)
        panels.append(img)
    cv2.imwrite(str(out / "heat.png"), np.hstack(panels + [_legend(240, floor, top_m)]))

    rows = [dict(rank=k, index=int(bi), part_id=pile["plan"][bi]["part_id"],
                 path_mm=float(m["path_m"][bi] * 1e3), envelope_mm=float(m["envelope_m"][bi] * 1e3),
                 peak_speed_mm_s=float(m["peak_speed_mps"][bi] * 1e3),
                 peak_ang_speed_rad_s=float(m["peak_ang_speed_rps"][bi]),
                 onset_s=None if math.isnan(m["onset_s"][bi]) else float(m["onset_s"][bi]))
            for k, bi in enumerate(worst, 1)]
    for r_ in rows:
        left = off_table_time(times, poses[:, r_["index"], :3])
        if left is not None:
            r_["off_table_s"] = left
            r_["annotation"] = "rolled/slid off the table edge and then fell freely; not an explosion"
    gate = {k: s.get(k) for k in ("status", "worst_path_index", "worst_path_m", "worst_envelope_m", "max_motion_m",
                                  "window_s", "start_tick", "end_tick")}
    moving = int((m["envelope_m"] >= floor).sum())
    result = dict(pile_dir=str(pile_dir), acceptance=pile.get("acceptance"), window_s=[t0, t1],
                  recorded_frames_in_window=m["frames"], parts=len(pile["plan"]), parts_moving_over_floor=moving,
                  gate=gate, top_movers=rows, videos=videos, presentation_only=True, not_for_training=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=1))
    lines = [f"# {pile_dir.parent.name}/{pile_dir.name}"]
    lines += [f"ANNOTATION: #{r_['index']} {r_['part_id']} left the table at t={r_['off_table_s']:.2f} s and then fell "
              "freely (no floor below the table); its large distance/speed is free fall, not an explosion."
              for r_ in rows if "off_table_s" in r_]
    lines += [
             f"Gate window {t0:.2f}-{t1:.2f} s ({m['frames']} recorded frames). Gate verdict: {s.get('status')}; "
             f"gate worst #{s.get('worst_path_index')} path {1e3*(s.get('worst_path_m') or 0):.2f} mm, envelope "
             f"{1e3*(s.get('worst_envelope_m') or 0):.2f} mm (1 kHz ticks; limit {1e3*floor:.2g} mm).",
             f"{moving}/{len(pile['plan'])} parts moved more than {1e3*floor:.2g} mm in the window.", "",
             "| rank | part | path mm (30 Hz) | moved mm | peak mm/s | peak rad/s | onset s |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r_['rank']} | #{r_['index']} {r_['part_id']} | {r_['path_mm']:.2f} | {r_['envelope_mm']:.2f} | "
              f"{r_['peak_speed_mm_s']:.1f} | {r_['peak_ang_speed_rad_s']:.2f} | "
              f"{'still moving at end' if r_['onset_s'] is None else ''}{'' if r_['onset_s'] is None else f'{r_['onset_s']:.2f}'} |"
              for r_ in rows]
    lines += ["", "Recorded path/speed are 30 Hz lower bounds (high-frequency jitter aliases away); "
              "onset = end of the part's last 0.5 s rest at the gate's rate. Presentation only, not training data."]
    (out / "note.md").write_text("\n".join(lines) + "\n")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("piles", nargs="+", type=Path)
    ap.add_argument("--spp", type=int, default=512)
    ap.add_argument("--top", type=int, default=3)
    a = ap.parse_args()
    rpv = _load_renderer_module()
    from so101.behavior_live_rgb import known_render_profile
    profile = known_render_profile()
    profile["samples"] = a.spp
    index_path = a.out / "locators.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else dict(
        schema="pile-failure-diagnostics-v1", presentation_only=True, not_for_training=True,
        note="Heat colours and overlays are presentation only and must never be used for training.", piles=[])
    for pile_dir in a.piles:
        name = f"{pile_dir.parent.name}_{pile_dir.name}"
        res = diagnose(rpv, pile_dir, a.out / name, profile, a.top)
        index["piles"] = [p for p in index["piles"] if p["id"] != name] + [dict(
            id=name, dir=str(a.out / name), spp=a.spp, top=res["top_movers"][0],
            sha256={f: hashlib.sha256((a.out / name / f).read_bytes()).hexdigest()
                    for f in ("closeup.mp4", "closeup_slowmo.mp4", "heat.png", "note.md", "metrics.json")})]
        print(name, res["top_movers"][0], flush=True)
    index_path.write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
