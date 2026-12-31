"""Large tabletop piles from a pile-eligible catalog list, native Rust only, with
full generation pose recordings for video rendering.

Parts are sampled uniformly over the whole eligible list (by part ID), dropped in
batches above the current pile top using the engine's own collision bounds,
then settled. Every body pose is recorded every 1/30 s of simulated time for the
WHOLE generation (bodies not yet spawned are NaN). No MuJoCo, no replay.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import legophys
import legophys._native

from so101.pile_catalog import publish_catalog, store_for

TABLE_Z = -.003
import os as _os
SNAP_TICKS = sorted(int(t) for t in _os.environ.get("PILE_SNAPSHOT_TICKS", "").split(",") if t)
HIRATE_FROM = int(_os.environ.get("PILE_HIRATE_FROM_TICK", "0") or 0)  # per-tick poses after this tick
SNAP_DIR = Path(_os.environ.get("PILE_SNAPSHOT_DIR", "."))
LAST = {}
DROP_GAP = .005  # spawn 5 mm above the local surface under each part's footprint
BATCH_SETTLE_S = .6
RESETTLE_S, WATCHED_S = 5, 31  # A pile set up anew must stay for as long as post_accept_gate.py watches it; after each of these parts it is asked whether it still does.
STAYS = .5, .4, .04  # What counts as no motion then: millimetres from its start, and within a second at most millimetres and radians of path. A little less than that check allows.
HEAP_MAX = .05  # prefer drop spots whose local surface is <= 5 cm above the table
# v13-rim tray rim (Matt, via coordinator). Engine table = fixed cuboid half extents 400x400x10 mm with its
# top at the table surface (legophys src/pile/python.rs:53, per Physics B). Rim outer faces sit on the table
# edge; walls are inside the footprint. Single source of truth: change sizes here only.
RIM = {"rule": "v13-rim", "table_half_extent_m": 0.400, "thickness_m": 0.005, "height_above_table_m": 0.015,
       "friction": "table material (engine default)"}


def rim_boxes(rim=RIM, table_z=None):
    """Four static walls: (centre_xyz_m, half_extents_m). Corners overlap (static geometry)."""
    tz = TABLE_Z if table_z is None else table_z
    e, t, h = rim["table_half_extent_m"], rim["thickness_m"], rim["height_above_table_m"]
    c, zc = e - t / 2, tz + h / 2
    return [([+c, 0., zc], [t / 2, e, h / 2]), ([-c, 0., zc], [t / 2, e, h / 2]),
            ([0., +c, zc], [e, t / 2, h / 2]), ([0., -c, zc], [e, t / 2, h / 2])]


def region_limit_m():
    """on_table_region bound: rim inner face for v13-rim, else the legacy 0.3 m."""
    return RIM["table_half_extent_m"] - RIM["thickness_m"] if USE_RIM else 0.3


def add_rim(world, rim=RIM):
    """Add the rim via the engine's static-box API; refuse (never fake with dynamic bodies) if absent."""
    if not hasattr(world, "add_static_box"):
        raise SystemExit("v13-rim requires World.add_static_box (not in this legophys build)")
    return [world.add_static_box(list(map(float, c)), list(map(float, h)), [1., 0., 0., 0.]) for c, h in rim_boxes(rim)]
SPAWN_RULE = ("v12b-defer: local surface from settled (speed <= 0.05 m/s) parts only; this batch's spawns and "
              "still-moving parts are obstacles; parts with no obstacle-free spot are deferred to the next batch")
MOVING_SPEED = .05  # m/s: faster earlier parts are treated as in flight, not as surface
MAX_WAITS = 20  # consecutive empty batches before moving parts are treated as surface (recorded)
USE_RIM = False
RIM_IDS = []
FPS = 30
ANNULUS = None  # (centre x, centre y, inner radius, outer radius, half box): part centres spread over the arm's reach
FOOTPRINT_MARGIN = .002  # Room an annulus spawn keeps to the rim's inner faces.


def sample_xy(rng, region):
    """Spawn centre: uniform in the square, or uniform by area in the annulus clipped to its box."""
    if ANNULUS is None:
        return rng.uniform(-region, region, 2)
    cx, cy, inner, outer, box = ANNULUS
    for _ in range(1000):
        r, a = math.sqrt(rng.uniform(inner * inner, outer * outer)), rng.uniform(-math.pi, math.pi)
        p = np.array([cx + r * math.cos(a), cy + r * math.sin(a)])
        if np.all(np.abs(p) <= box):
            return p
    raise RuntimeError("the annulus does not reach into its box")


def clears_rim(pts, lo, hi):
    """Whether a spawn footprint stays inside the rim, with extra room for parts tall enough to topple over it."""
    span = float((pts.max(0) - pts.min(0)).max())
    margin = FOOTPRINT_MARGIN + max(0., span - RIM["height_above_table_m"])
    return max(np.abs(lo).max(), np.abs(hi).max()) <= region_limit_m() - margin


def sha(b):
    return hashlib.sha256(b).hexdigest()


def rot(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])


def corners(b):
    lo, hi = np.asarray(b)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def random_q(rng):
    q = rng.normal(size=4)  # uniform random orientation
    return q / np.linalg.norm(q)


def shape_points(part_text):
    """Tight sample points of all collision shapes in the part frame (for drop heights)."""
    pts = []
    for s in json.loads(part_text)["shapes"]:
        k = s["kind"]
        if k == "box":
            h = np.asarray(s["half_extents_m"])
            local = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h
        elif k == "convex_hull":
            local = np.asarray(s["vertices_m"], float)
        elif k in ("cylinder", "annular_tube"):
            r = s.get("radius_m", s.get("outer_radius_m"))
            a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            ring = np.stack([r * np.cos(a), r * np.sin(a)], 1)
            hl = s["half_length_m"]
            local = np.vstack([np.c_[ring, np.full(24, z)] for z in (-hl, hl)])
        else:
            raise ValueError(f"unknown shape kind {k}")
        q = s["pose"]["quat"]
        pts.append(local @ rot(q).T + np.asarray(s["pose"]["xyz"]))
    return np.vstack(pts)


def load_list(path, exclude_kinds=(), pieces_dir=None, engine_override=False):
    p = Path(path)
    withdrawn = p.with_name(p.stem + ".WITHDRAWN.json")
    if withdrawn.exists():  # catalog worker's withdrawal marker (same rule as pile-eligible-277/load_pile_list.py)
        raise SystemExit(f"refusing withdrawn pile list {p.name}: see {withdrawn}")
    raw = Path(path).read_bytes()
    listing = json.loads(raw)
    native = sha(Path(legophys._native.__file__).read_bytes())
    eng = listing.get("engine", {})
    if eng and not engine_override and (eng.get("version") != legophys.__version__ or eng.get("native_sha256") != native):
        raise RuntimeError(f"running engine {legophys.__version__}/{native[:12]} differs from list engine {eng}")
    parts, excluded = {}, {}
    objects = None if pieces_dir else store_for(p) / "objects"
    for item in listing["parts"]:
        want = item.get("manifest_sha256") or item["sha256"]
        src = Path(pieces_dir) / f"{item['part_id']}.json" if pieces_dir else objects / f"{want}.json"
        text = src.read_bytes()
        if sha(text) != want:
            raise RuntimeError(f"manifest hash mismatch: {item['manifest']}")
        kinds = {s["kind"] for s in json.loads(text)["shapes"]}
        if kinds & set(exclude_kinds):
            excluded[item["part_id"]] = sorted(kinds & set(exclude_kinds))
            continue
        w = legophys.World.from_catalog_part(text.decode(), xyz=[0., 0., 1.], wxyz=[1., 0., 0., 0.])
        p = w.body_mass_properties()[0]
        parts[item["part_id"]] = {"text": text.decode(), "sha256": want, "manifest": item["manifest"],
                                  "bounds_m": p["collision_bounds_m"], "mass_kg": p["mass_kg"],
                                  "points": shape_points(text.decode())}
    return raw, listing, parts, native, excluded


class Recorder:
    def __init__(self, world, total, enabled=True):
        self.enabled = enabled
        self.w, self.total, self.frames, self.times = world, total, [], []
        self.every = max(1, round(1 / FPS / world.dt))
        self.hi, self.hi_t = [], []
        self.offset = 0.

    def go_on(self, world, before):
        """Record ``world`` next, whose clock begins at 0, as from ``before`` seconds on."""
        self.w, self.offset = world, before

    def snap(self):
        if not self.enabled:
            return
        p = np.full((self.total, 7), np.nan, np.float32)
        cur = np.asarray(self.w.poses(), np.float32)
        p[:len(cur)] = cur
        self.frames.append(p)
        self.times.append(self.offset + self.w.time)

    def run(self, ticks, settle_check=False):
        done = 0
        while done < ticks:
            n = min(self.every, ticks - done)
            nxt = [t for t in SNAP_TICKS if self.w.tick < t <= self.w.tick + n]
            if nxt:  # split the chunk so a diagnostic snapshot lands on an exact tick
                k = nxt[0] - self.w.tick
                self.w.step(k)
                (SNAP_DIR / f"tick{self.w.tick}.snapshot").write_bytes(bytes(self.w.save()))
                if n - k:
                    self.w.step(n - k)
            elif self.enabled and HIRATE_FROM and self.w.tick + n > HIRATE_FROM:
                for _ in range(n):  # per-tick recording for gate-window diagnosis (same total stepping)
                    self.w.step(1)
                    if self.w.tick > HIRATE_FROM:
                        self.hi.append(np.asarray(self.w.poses(), np.float64))
                        self.hi_t.append(self.w.time)
            else:
                self.w.step(n)
            done += n
            if n == self.every:
                self.snap()
            if settle_check and self.w.time > 1.5 and self.w.settlement(criterion="path")["settled"]:
                return True
        return False


def generator_provenance():
    import subprocess
    here = Path(__file__).resolve()
    def git(*args):
        return subprocess.run(["git", "-C", str(here.parent), *args], capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain")),
            "script_sha256": sha(here.read_bytes()), "spawn_rule": SPAWN_RULE}


def stays(track):
    """Whether no piece moves on ``track``, poses [frames, pieces, 7] at ``FPS``, by more than ``STAYS``."""
    net = np.linalg.norm(track[-1, :, :3] - track[0, :, :3], axis=1).max() * 1e3
    way = np.linalg.norm(np.diff(track[:, :, :3], axis=0), axis=2) * 1e3
    turn = 2 * np.arccos(np.clip(np.abs((track[1:, :, 3:] * track[:-1, :, 3:]).sum(2)), 0, 1))
    second = lambda steps: max((steps[i:i + FPS].sum(0).max() for i in range(max(1, len(steps) - FPS + 1))))
    return bool(net <= STAYS[0] and second(way) <= STAYS[1] and second(turn) <= STAYS[2])


def cold(parts, plan, poses):
    """A world with the pieces of ``plan`` at ``poses``, at rest and with nothing remembered."""
    world = None
    for p, q in zip(plan, poses.tolist()):
        if world is None:
            world = legophys.World.from_catalog_part(parts[p["part_id"]]["text"], xyz=q[:3], wxyz=q[3:])
            if USE_RIM:
                RIM_IDS[:] = add_rim(world)
        else:
            world.add_catalog_part(parts[p["part_id"]]["text"], q[:3], q[3:])
    return world


def build_pile(rng, parts, count, batch, settle_s, region, *, record_generation=True, save_snapshot=True, resettle=0):
    ids = [str(x) for x in rng.choice(sorted(parts), size=count, replace=True)]
    plan, world, rec = [], None, None
    LAST["plan"] = plan  # exposed so an engine exception can still dump the exact spawn plan
    spawn_overlaps = []
    top = TABLE_Z
    pending = list(ids)  # SPAWN_RULE "defer": parts with no clash-free spot wait for the next batch
    deferrals = 0
    waits = total_waits = 0
    waits_exhausted = False
    while pending:
        chunk, pending = pending[:batch], pending[batch:]
        side = math.ceil(math.sqrt(len(chunk)))
        qs = [random_q(rng) for _ in chunk]
        pts_all = [parts[pid]["points"] @ rot(q).T for pid, q in zip(chunk, qs)]
        # cell pitch fits the largest rotated footprint in this batch: no forced initial overlap
        pitch = max(2 * region / side, max(float((p.max(0) - p.min(0))[:2].max()) for p in pts_all) + .004)
        half = pitch * side / 2
        poses_now = np.asarray(world.poses()) if world is not None else np.zeros((0, 7))
        vel_now = np.asarray(world.velocities()) if world is not None else np.zeros((0, 6))
        boxes = []
        batch_boxes = []  # in-flight obstacles: this batch's spawns plus still-moving earlier parts
        for p, ps, v in zip(plan, poses_now, vel_now):
            c = parts[p["part_id"]]["points"] @ rot(ps[3:]).T + ps[:3]
            if np.linalg.norm(v[:3]) > MOVING_SPEED and waits < MAX_WAITS:
                batch_boxes.append((c.min(0), c.max(0)))
            else:
                boxes.append((c.min(0), c.max(0)))
        deferred = []
        cells = rng.permutation(side * side)[:len(chunk)]
        for pid, q, pts, cell in zip(chunk, qs, pts_all, cells):
            # Compact layout: random xy inside the pile region; vertical clearance comes from
            # the local-height rule below, so xy overlap with earlier parts is allowed.
            center = (pts.max(0) + pts.min(0))[:2] / 2
            ext_lo, ext_hi = pts.min(0)[:2] - center, pts.max(0)[:2] - center
            def local_top(xy):
                lo_xy, hi_xy = pts.min(0)[:2] + xy, pts.max(0)[:2] + xy
                top = TABLE_Z
                for blo, bhi in boxes:  # settled parts only; in-flight same-batch parts never form a "surface"
                    if np.all(np.minimum(hi_xy, bhi[:2]) > np.maximum(lo_xy, blo[:2])):
                        top = max(top, float(bhi[2]))
                return top
            best = None
            for _try in range(40):  # prefer the lowest free spot; avoid same-batch parts and tall stacks
                xy = sample_xy(rng, region) - center
                lo_t, hi_t = ext_lo + xy + center, ext_hi + xy + center
                if ANNULUS is not None and not clears_rim(pts, lo_t, hi_t):
                    continue
                clash = any(np.all(np.minimum(hi_t, bh[:2]) > np.maximum(lo_t, bl[:2])) for bl, bh in batch_boxes)
                if clash:
                    continue
                top = local_top(xy)
                if best is None or top < best[0]:
                    best = (top, xy, top)
                if top <= TABLE_Z + HEAP_MAX:
                    break
            if best is None:  # every try overlaps an in-flight part of this batch: defer to the next batch
                deferred.append(pid)
                deferrals += 1
                continue
            _, xy, local = best
            z = local + DROP_GAP - pts[:, 2].min()
            batch_boxes.append((pts.min(0) + [xy[0], xy[1], z], pts.max(0) + [xy[0], xy[1], z]))
            xyz = [float(xy[0]), float(xy[1]), float(z)]
            if world is None:
                world = legophys.World.from_catalog_part(parts[pid]["text"], xyz=xyz, wxyz=q.tolist())
                if USE_RIM:
                    RIM_IDS[:] = add_rim(world)
                rec = Recorder(world, count, enabled=record_generation)
                rec.snap()
            else:
                world.add_catalog_part(parts[pid]["text"], xyz, q.tolist())
            plan.append({"part_id": pid, "spawn_xyz_m": xyz, "spawn_wxyz": q.tolist(),
                         "spawn_time_s": world.time, "manifest_sha256": parts[pid]["sha256"]})
        pending = deferred + pending
        n_new = len(chunk) - len(deferred)
        if n_new == 0:  # everything blocked by moving parts: let the pile settle a bit, then retry
            waits += 1
            total_waits += 1
            waits_exhausted = waits_exhausted or waits >= MAX_WAITS
            rec.run(round(BATCH_SETTLE_S / world.dt))
            continue
        waits = 0
        first_new = len(plan) - n_new + 1  # internal ids of this batch start here
        spawn_overlap_mm = max([-g for a_, b_, g in world.current_contacts() if max(a_, b_) >= first_new], default=0.) * 1e3
        spawn_overlaps.append(spawn_overlap_mm)
        rec.run(round(BATCH_SETTLE_S / world.dt))
    world.configure_settlement(1., max_motion_m=1e-4)
    rec.run(round(settle_s / world.dt), settle_check=True)
    settlement = world.settlement(criterion="path")
    # A pile is used as its poses alone. What holds it here is also the load that friction took up while pieces came down;
    # without that some slide on by millimetres. So it is set up anew from its poses until it stays as it is.
    moved_mm = []
    for _ in range(resettle):
        begin, before, seen = np.asarray(world.poses()), rec.offset + world.time, len(rec.frames)
        world = cold(parts, plan, begin)
        rec.go_on(world, before)
        world.configure_settlement(1., max_motion_m=1e-4)
        track = [begin]
        for k in range(1, round(WATCHED_S * FPS) + 1):
            rec.run(rec.every)
            track.append(np.asarray(world.poses()))
            if k % (RESETTLE_S * FPS) == 0 and not stays(np.stack(track)):
                break
        moved_mm.append(float(np.linalg.norm(track[-1][:, :3] - begin[:, :3], axis=1).max() * 1e3))
        settlement = world.settlement(criterion="path")
        if stays(np.stack(track)):  # This start is kept: from it the engine does the same every time.
            world = cold(parts, plan, begin)
            rec.go_on(world, before)
            del rec.frames[seen:], rec.times[seen:]
            break
    if moved_mm or not rec.times or rec.times[-1] != rec.offset + world.time:
        rec.snap()  # final frame exactly at the end state, so the recording matches final poses
    poses = np.asarray(world.poses())
    contacts = world.current_contacts()
    rim_ids = set(RIM_IDS)
    rim_touch = sorted({(b if a in rim_ids else a) for a, b, g in contacts if (a in rim_ids) != (b in rim_ids)})
    deepest_mm = max([-g for _, _, g in contacts], default=0.) * 1e3
    checks = {"finite": bool(np.isfinite(poses).all() and settlement["finite"]),
              "settled": bool(settlement["settled"]),
              # Corrected: part origins may legitimately lie below the surface (LDraw frames);
              # a fallen-through part has its whole rotated collision AABB below the table.
              "no_part_below_table": bool(min(float((corners(parts[p["part_id"]]["bounds_m"]) @ rot(ps[3:]).T + ps[:3])[:, 2].max())
                                              for p, ps in zip(plan, poses)) > TABLE_Z),
              # v13-rim: the region is the rim interior (inner faces, from RIM). The legacy 0.3 m bound was an
              # ad-hoc "still on the table" sanity check with no reach/camera basis; with a rim, the rim defines
              # the table. Non-rim runs (v12b, frozen b99bc78) keep 0.3 m for comparability.
              "on_table_region": bool(np.abs(poses[:, :2]).max() <= region_limit_m()),
              "deepest_overlap_le_1mm": bool(deepest_mm <= 1.)}
    return {"plan": plan, "final_poses_xyzwxyz": poses.tolist(), "simulated_s": rec.offset + world.time, "ticks": round((rec.offset + world.time) / world.dt), "resettled_mm": moved_mm,
            "final_velocities": [list(v) for v in world.velocities()],
            "final_overlaps_internal_ids": [list(c) for c in contacts],
            "dt_s": world.dt, "settlement": settlement, "deepest_overlap_mm": deepest_mm,
            "max_spawn_overlap_mm": max(spawn_overlaps), "spawn_deferrals": deferrals,
            "scene": {"rim": dict(RIM, boxes=rim_boxes(), static_ids=list(RIM_IDS)) if USE_RIM else None},
            "on_table_region_limit_m": region_limit_m(), **({"spawn_annulus": list(ANNULUS)} if ANNULUS else {}),
            "static_geometry": [{"name": n, "type": "box", "pos": c, "half_size": h, "quat": [1., 0., 0., 0.]}
                                for n, (c, h) in zip(["rim_px", "rim_nx", "rim_py", "rim_ny"], rim_boxes())] if USE_RIM else [],
            "rim_contact_parts": [{"internal_id": i, "part_id": plan[i - 1]["part_id"]} for i in rim_touch
                                  if 1 <= i <= len(plan)] if USE_RIM else None,
            "spawn_waits": total_waits, "spawn_waits_exhausted": waits_exhausted,
            "max_spawn_height_above_table_m": max(p["spawn_xyz_m"][2] for p in plan) - TABLE_Z,
            "clean_overlap_le_0p1mm": bool(deepest_mm <= .1), "overlap_count": len(contacts),
            "checks": checks, "passed": all(checks.values()),
            "snapshot": bytes(world.save()) if save_snapshot else None, "frames": np.stack(rec.frames) if rec.frames else None,
            "frame_times": np.asarray(rec.times),
            "hirate": (np.stack(rec.hi), np.asarray(rec.hi_t)) if rec.hi else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eligible", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--piles", type=int, default=5)
    ap.add_argument("--min-parts", type=int, default=60)
    ap.add_argument("--max-parts", type=int, default=150)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--region-m", type=float, default=.04)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--settle-s", type=float, default=15.)
    ap.add_argument("--resettle", type=int, default=0, help="most times that a settled pile is set up anew from its poses and settled again, until it stays")
    ap.add_argument("--max-attempts", type=int, default=0)
    ap.add_argument("--record-generation", action="store_true", help="Save drop-animation traces and failed attempts for debugging")
    ap.add_argument("--exclude-shape-kind", action="append", default=[])
    ap.add_argument("--status", default="", help="provisional status label recorded in every pile")
    ap.add_argument("--engine-override", action="store_true",
                    help="run on a different engine than the list's admission engine (recorded in every output)")
    ap.add_argument("--pieces-dir", default=None)
    ap.add_argument("--catalog-store", type=Path, default=None, help="Shared immutable pile catalog store")
    ap.add_argument("--scene-rule", choices=["none", "v13-rim"], default="none",
                    help="v13-rim adds the static tray rim (RIM constant); needs World.add_static_box")
    ap.add_argument("--spawn-annulus", type=float, nargs=5, metavar=("CX", "CY", "INNER", "OUTER", "HALF_BOX"),
                    help="spread part centres over this annulus in the pile frame, in metres, instead of the --region-m square")
    a = ap.parse_args()
    global USE_RIM, ANNULUS
    USE_RIM = a.scene_rule == "v13-rim"
    ANNULUS = tuple(a.spawn_annulus) if a.spawn_annulus else None
    gen = generator_provenance()
    if _os.environ.get("PILE_REQUIRE_CLEAN") == "1" and (gen["dirty"] or not gen["commit"]):
        raise SystemExit(f"refusing to generate: generator tree dirty or uncommitted ({gen})")
    raw, listing, parts, native, excluded = load_list(a.eligible, a.exclude_shape_kind, a.pieces_dir, a.engine_override)
    a.output.mkdir(parents=True, exist_ok=True)
    engine = {"engine": "legophys", "version": legophys.__version__, "native_sha256": native,
              "note": "development engine, not the collector's pinned engine"}
    source = {"path": str(a.eligible), "sha256": sha(raw), "excluded_shape_kinds": a.exclude_shape_kind,
              "list_admission_engine": listing.get("engine"), "engine_override": a.engine_override,
              "excluded_parts": excluded, "status": a.status or None, "generator": gen}
    store = store_for(a.output, a.catalog_store)
    catalog, shared_pieces = publish_catalog(store, {p: v["sha256"] for p, v in parts.items()},
                                             lambda p: parts[p]["text"].encode("utf-8"))
    # Old consumers can still open pieces/<id>.json without a per-seed copy.
    pieces_link = a.output / "pieces"
    if not pieces_link.exists() and not pieces_link.is_symlink():
        pieces_link.symlink_to(_os.path.relpath(shared_pieces, a.output), target_is_directory=True)
    if not pieces_link.is_symlink() or pieces_link.resolve() != shared_pieces.resolve():
        raise ValueError("output has a different or unmigrated catalog; use a fresh output")
    rng = np.random.default_rng(a.seed)
    attempts_path = a.output / "attempts.jsonl"
    n = len(list(a.output.glob("pile_*")))
    k = 0
    limit = a.max_attempts or a.piles * 3
    while n < a.piles and k < limit:
        k += 1
        count = int(rng.integers(a.min_parts, a.max_parts + 1))
        t0 = time.time()
        try:
            r = build_pile(rng, parts, count, a.batch, a.settle_s, a.region_m,
                           record_generation=a.record_generation, save_snapshot=a.record_generation, resettle=a.resettle)
        except BaseException as e:  # engine panic etc.: record as failed attempt, never hide
            row = {"seed": a.seed, "attempt": k, "parts": count, "passed": False, "error": repr(e)[:500]}
            d = a.output / f"error_attempt_s{a.seed}_{k:04d}"
            d.mkdir()
            (d / "spawn-plan.json").write_text(json.dumps({"error": repr(e)[:2000], "engine": engine,
                "pile_eligible_list": source, "count": count, "plan_spawned_before_error": LAST.get("plan", [])}, indent=1))
            row["spawn_plan"] = str(d / "spawn-plan.json")
            with attempts_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            continue
        snap, frames, ftimes = r.pop("snapshot"), r.pop("frames"), r.pop("frame_times")
        row = {"seed": a.seed, "attempt": k, "parts": count, "passed": r["passed"], "checks": r["checks"],
               "deepest_overlap_mm": r["deepest_overlap_mm"], "max_spawn_overlap_mm": r["max_spawn_overlap_mm"],
               "clean_overlap_le_0p1mm": r["clean_overlap_le_0p1mm"],
               "simulated_s": r["simulated_s"], "wall_s": time.time() - t0,
               "distinct_part_ids": len({p["part_id"] for p in r["plan"]})}
        if r["passed"]:
            n += 1
            d = a.output / f"pile_{n:04d}"
        else:
            d = a.output / f"failed_attempt_s{a.seed}_{k:04d}"
        if r["passed"] or a.record_generation:
            d.mkdir()
            hr = r.pop("hirate", None)
            doc = {"schema": "rust-catalog-pile-v3", "status": a.status or None,
                   "acceptance": "PASSED" if r["passed"] else "FAILED (not a pile; recording kept for review)",
                   "engine": engine, "catalog_id": catalog, "pile_eligible_list": source, **r}
            if a.record_generation:
                (d / "world.snapshot").write_bytes(snap)
                doc["snapshot_sha256"] = sha(snap)
                if hr is not None:
                    np.savez_compressed(d / "hirate-poses.npz", poses_xyzwxyz=hr[0], time_s=hr[1],
                                        from_tick=HIRATE_FROM, note="every tick after from_tick, float64")
                recording = d / "generation-poses.npz"
                np.savez_compressed(recording, poses_xyzwxyz=frames, time_s=ftimes,
                                    part_ids=np.asarray([p["part_id"] for p in r["plan"]]))
                doc["generation_recording"] = {"path": recording.name, "fps_sim_time": FPS,
                                               "frames": int(len(frames)), "sha256": sha(recording.read_bytes())}
            (d / "pile.json").write_text(json.dumps(doc, indent=1))
            row["pile"] = d.name
        with attempts_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    (a.output / "manifest.json").write_text(json.dumps({"schema": "rust-catalog-pile-set-v3", "engine": engine,
        "catalog_id": catalog, "pile_eligible_list": source,
        "parts": {p: {k2: v[k2] for k2 in ("manifest", "sha256", "bounds_m", "mass_kg")} for p, v in parts.items()},
        "published_piles": n, "attempts_log": "attempts.jsonl", "table_z_m": TABLE_Z,
        "limitations": ["Native settled-pile checks only; not grasp/clutch/force/hardware qualification",
                        "Nominal unmeasured material"]}, indent=1))


if __name__ == "__main__":
    main()
