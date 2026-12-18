#!/usr/bin/env python3
"""Trajectory collection over a pile pool (tooling; collection needs the coordinator's go).

For each ACCEPTED pile of POOL (the union of every batch's accepted.json, in batch order), run the dense-pick harness's
sequential clearing (dense_seq.py: dense_fixed plan -> dense_run/pp_record pick -> end state is the next start), then
run dense_verify.py on every pick npz. A trajectory is VERIFIED iff the npz exists, the pick placed the part, the
verify ran, energy excess <= +1 uJ (blocks in --energy-blocks), replay_max_dev_mm <= --replay-eps (default 0.0), and
(with --reject-ejection) no ejection flag. Nothing is ever deleted; unverified trajectories stay on disk, marked so.

Output layout (OUT is never inside POOL):
  OUT/RUN.json                       config + provenance, written once; a later run must match it (resume safety)
  OUT/piles/<batch>/<seed>/          harness outputs (seq.jsonl, plan*.jsonl, pick*_t*.npz/.log, state*.npy)
                         verify_*.json, traj.jsonl (one manifest line per trajectory), DONE.json (pile summary)
  OUT/shard_<i>of<n>.log / .jsonl    per-shard progress log and per-pile summaries (with wall time)
Resume: a pile with DONE.json is skipped. A pile dir without DONE.json (interrupted) is renamed to
<seed>.partial-<utc> (kept, never deleted) and redone from scratch.
Failure categories (per trajectory "failure", per pile "stop"):
  no_npz (aborted before motion), not_placed, release_not_clear, verify_crash, verify_energy, verify_replay,
  verify_ejection, verify_config_mismatch; pile-level: seq_crash, seq_timeout, no_feasible_target, max_fails, max_picks.
Verified rule (dense-pick @5728b51 + coordinator): placed, release_check in {clear, cleared_after_away},
energy_transport_place.system_excess_uJ <= +1 uJ (energy_whole logged only), replay_max_dev_mm == 0.0, no ejection_flag.
Keep every state*.npy: verify rebuilds sequential picks from the START_POSES path recorded in the npz.

usage: collect_trajectories.py POOL OUT --harness DIR --wheel NAME:SHA [--shard I/N] [--max-piles K] [--piles seed,...]
Engine env set for the harness: LEGOPHYS_PROFILE=exact LEGOPHYS_STICK_R1=1 ARM_DT=0.002 ROBOT_FILE=... (+ --env K=V).
"""
import argparse, datetime, hashlib, json, os, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("pool", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--harness", type=Path, required=True, help="dense-pick worktree (helper/dense-pick/main), must be clean")
ap.add_argument("--wheel", required=True, help="wheel name:sha256 (provenance)")
ap.add_argument("--python", default=sys.executable, help="python of the release venv (runs the harness)")
ap.add_argument("--robot", default="/mnt/dockyard/lego-robot-data/outputs/dense-pick/scan/robot-6d84c235.json",
                help="dense-pick's robot (sha 6d84c235); the census robot b0212e82 differs")
ap.add_argument("--placement", default="search", choices=["search", "sparse", "dense"],
                help="search (default; Matt's ruling: base pose chosen per target, never reject for reach/orientation): "
                     "place = dense_seq_bs.py, grasp/view = base_search.py per target, push = push_try's own pose; "
                     "sparse: FIXED_OFFX=0.22 FIXED_OFFY=0 PILE_YAW_DEG=0 (legacy); dense: dense_fixed PILE_CX centring (legacy)")
ap.add_argument("--search-cap", type=int, default=12, help="max base_search calls per command per pile (grasp/view)")
ap.add_argument("--shard", default="0/1")
ap.add_argument("--max-piles", type=int, default=0, help="stop after K piles in this shard (smoke tests)")
ap.add_argument("--piles", default="", help="comma list of seed dir names to restrict to (smoke tests)")
ap.add_argument("--max-picks", type=int, default=0, help="0 = number of parts in the pile")
ap.add_argument("--max-fails", type=int, default=2)
ap.add_argument("--pile-timeout-s", type=float, default=6 * 3600)
ap.add_argument("--verify-timeout-s", type=float, default=3600)
ap.add_argument("--energy-blocks", default="energy_transport_place",
                help="gate blocks (dense-pick: transport/place only; energy_whole is logged, not gated)")
ap.add_argument("--replay-eps", type=float, default=0.0)
ap.add_argument("--reject-ejection", action="store_true",
                help="legacy: reject ejection_flag. Default OFF (Matt's ruling: arm-caused ejection is a metric, not a gate)")
ap.add_argument("--env", action="append", default=[], help="extra harness env K=V (recorded)")
ap.add_argument("--commands", default="place",
                help="comma list of place,grasp,push,view. place = sequential clearing (dense_seq); grasp/push/view are "
                     "single-command trajectories from the pile's initial state (grasp: GRASP_ONLY=1 on the first plan-feasible "
                     "target; view: CMD=view on the first plan-feasible target; push: push_try.py scan -> run, up to --push-tries)")
ap.add_argument("--push-tries", type=int, default=3)
ap.add_argument("--view-tries", type=int, default=2)
ap.add_argument("--grasp-tries", type=int, default=2)
ap.add_argument("--cmd-timeout-s", type=float, default=3600)
a = ap.parse_args()
CMDS = [c for c in a.commands.split(",") if c]
for c in CMDS:
    if c not in ("place", "grasp", "push", "view"):
        sys.exit(f"unknown command {c}")

SI, SN = (int(x) for x in a.shard.split("/"))
HP = a.harness / "rust/legophys/grasp/pile_pick"
for f in ("dense_seq.py", "dense_verify.py", "dense_fixed.py", "dense_run.py", "pp_record.py") + \
        (("base_search.py", "dense_seq_bs.py") if a.placement == "search" else ()) + \
        (("cmd_record.py",) if {"push", "view"} & set(CMDS) else ()) + (("push_try.py",) if "push" in CMDS else ()):
    if not (HP / f).exists():
        sys.exit(f"harness file missing: {HP / f}")
if str(a.out.resolve()).startswith(str(a.pool.resolve()) + "/"):
    sys.exit("OUT must not be inside POOL")


def sh(*cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


if sh("git", "status", "--porcelain", "--untracked-files=no", cwd=a.harness):
    sys.exit(f"harness worktree {a.harness} is dirty; refusing (provenance)")
harness_commit = sh("git", "rev-parse", "HEAD", cwd=a.harness)
robot_sha = hashlib.sha256(a.robot and Path(a.robot).read_bytes()).hexdigest()
ENV = dict(LEGOPHYS_PROFILE="exact", LEGOPHYS_STICK_R1="1", ARM_DT="0.002", ROBOT_FILE=a.robot,
           JAW_BAND_RULE="swept", OPEN_FRAC="0.3", TILT_CLEARS_MM="3.5,2.5")
if a.placement == "sparse":
    ENV.update(FIXED_OFFX="0.22", FIXED_OFFY="0", PILE_YAW_DEG="0")
RELEASE_OK = {"clear", "cleared_after_away"}
for kv in a.env:
    k, v = kv.split("=", 1); ENV[k] = v
# push: placement chosen by push_try (pile yawed so the target faces the robot); the draft cmd_record push stops a
# full standoff short, PUSH_OVER_MM=16 validated on ec70a6fd (impacts helper, push-cmd bc1e420)
PUSH_ENV = dict(PUSH_OVER_MM="16")
# per-command energy gate blocks (coordinator): place = transport/place window (--energy-blocks); grasp/view = whole run;
# push = push window (energy_transport_place includes the push phase) AND whole run. Each block: system_excess <= +1 uJ.
ENERGY_BLOCKS = dict(place=a.energy_blocks.split(","), grasp=["energy_whole"], view=["energy_whole"],
                     push=["energy_transport_place", "energy_whole"])
probe = subprocess.run([a.python, "-c", "import legophys,legophys._native as n,hashlib,json;"
                        "print(json.dumps([legophys.__version__,getattr(legophys,'CONFIG',None),"
                        "hashlib.sha256(open(n.__file__,'rb').read()).hexdigest()]))"],
                       env=dict(os.environ, **ENV), capture_output=True, text=True, check=True)
version, config, native = json.loads(probe.stdout.strip().splitlines()[-1])
if not config or "profile=exact" not in config or "STICK_R1=1" not in config:
    sys.exit(f"engine CONFIG lacks profile=exact / STICK_R1=1: {config!r}")

run = dict(pool=str(a.pool.resolve()), harness=str(a.harness.resolve()), harness_commit=harness_commit,
           python=a.python, legophys=version, native_sha256=native, legophys_config=config, wheel=a.wheel,
           robot_file=a.robot, robot_sha256=robot_sha, env=ENV, max_picks=a.max_picks, max_fails=a.max_fails,
           verify=dict(energy_blocks=a.energy_blocks.split(","), excess_max_uJ=1.0, replay_eps_mm=a.replay_eps,
                       reject_ejection=a.reject_ejection, release_gate=False, success_rule="matt-2026-12-18"), placement=a.placement)
if CMDS != ["place"]:   # older RUN.json files (place only) stay resume-compatible
    run.update(commands=CMDS, push_env=PUSH_ENV, push_tries=a.push_tries, view_tries=a.view_tries, grasp_tries=a.grasp_tries,
               energy_gate_blocks={c: ENERGY_BLOCKS[c] for c in CMDS})
a.out.mkdir(parents=True, exist_ok=True)
rf = a.out / "RUN.json"
if rf.exists():
    old = json.loads(rf.read_text())
    diff = {k: (old.get(k), v) for k, v in run.items() if old.get(k) != v}
    if diff:
        sys.exit(f"{rf} differs from this invocation (resume must use identical config): {json.dumps(diff)[:2000]}")
else:
    rf.write_text(json.dumps(run, indent=1))

piles = []
for b in sorted(a.pool.glob("batch_*"), key=lambda p: int(p.name.split("_")[1].split("-")[0])):
    if not (b / "spawn-heights.json").exists():   # batch still generating or not fully gated: never collect from it
        continue
    for e in json.loads((b / "accepted.json").read_text())["accepted"]:
        rel = e["pile"] if isinstance(e, dict) else e
        piles.append(b / rel)
if a.piles:
    want = set(a.piles.split(","))
    piles = [p for p in piles if p.parent.name in want]
piles = [p for i, p in enumerate(piles) if i % SN == SI]
LOG = open(a.out / f"shard_{SI}of{SN}.log", "a")
SUM = a.out / f"shard_{SI}of{SN}.jsonl"


def log(*x):
    s = f"{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')}Z " + " ".join(map(str, x))
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def verify(npz: Path, vout: Path, blocks=None):
    """Run dense_verify in a fresh process (it sets its env from the recording, LEGOPHYS_* before import)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("LEGOPHYS_")}
    try:
        p = subprocess.run([a.python, "-u", str(HP / "dense_verify.py"), str(npz), str(vout)], env=env,
                           capture_output=True, text=True, timeout=a.verify_timeout_s)
    except subprocess.TimeoutExpired:
        return None, "verify_crash", "timeout"
    (vout.with_suffix(".log")).write_text(p.stdout + p.stderr)
    if "CONFIG mismatch" in p.stdout + p.stderr:
        return None, "verify_config_mismatch", (p.stdout + p.stderr)[-300:]
    if p.returncode != 0 or not vout.exists():
        return None, "verify_crash", (p.stderr or p.stdout)[-300:]
    v = json.loads(vout.read_text())
    for blk in (blocks or ENERGY_BLOCKS["place"]):
        if not v[blk]["excess_le_1uJ"]:
            return v, "verify_energy", f"{blk} excess {v[blk]['system_excess_uJ']:.3f} uJ"
    if v["replay_max_dev_mm"] > a.replay_eps or v["replay_frames_compared"] == 0:
        return v, "verify_replay", f"replay dev {v['replay_max_dev_mm']} mm over {v['replay_frames_compared']} frames"
    if a.reject_ejection and v["ejection_flag"]:
        return v, "verify_ejection", f"{v['max_speed_part']} {v['max_other_part_speed_m_s']:.3f} m/s"
    return v, None, None


class _SkipPlace(Exception):
    pass


def base_pose(r):
    """Robot base pose relative to the pile for one recording (Matt: the base may be moved per target). The harness places
    the pile rigidly about the arm (yaw about the pile-frame origin, then offset); equivalently the base sits at the
    inverse transform in the pile frame. Values come from what the recording actually used (result env/offset_m), so
    verify-replay and the manifest agree."""
    import math
    env = r.get("env") or {}
    off = r.get("offset_m") or [env.get("OFFX"), env.get("OFFY")]
    try:
        yaw = float(env.get("PILE_YAW_DEG") or 0.0)
        ox, oy = float(off[0]), float(off[1])
    except (TypeError, ValueError):
        return dict(pile_yaw_deg=env.get("PILE_YAW_DEG"), pile_offset_m=off, base_in_pile_frame=None, source="env")
    c, s = math.cos(math.radians(-yaw)), math.sin(math.radians(-yaw))
    bx, by = -ox, -oy   # base (world origin) in the pile frame: R(-yaw) @ (0 - off)
    return dict(pile_yaw_deg=yaw, pile_offset_m=[ox, oy],
                base_in_pile_frame=dict(x_m=c * bx - s * by, y_m=s * bx + c * by, yaw_deg=-yaw),
                search=env.get("BASE_SEARCH"), source="recording")


def _mode_check_legacy(cmd, r):
    """(superseded by _mode_check below; kept for reference) Per-command success criterion (replaces placed/release for the single-command modes): (ok, failure, detail, outcome)."""
    if cmd == "grasp":
        g = r.get("grasp_hold") or {}
        out = dict(picked=r.get("picked"), lift_mm=r.get("lift_mm"), grasp_pass=r.get("grasp_pass"), **g)
        if r.get("grasp_pass"):
            return True, None, None, out
        if not r.get("picked"):
            return False, "mode_fail_grasp_not_lifted", f"lift {r.get('lift_mm')}", out
        if g.get("drift_mm") is not None and g["drift_mm"] > 2:
            return False, "mode_fail_grasp_dropped", f"in-jaw drift {g['drift_mm']:.2f} mm", out
        return False, "mode_fail_grasp_clearance", f"clear {g.get('clear_above_pile_mm')} mm", out
    if cmd == "view":
        v = r.get("view") or {}
        out = dict(max_center_offset_frac=v.get("max_center_offset_frac"), hold_ticks=v.get("hold_ticks"),
                   dist_mm_min_max=v.get("dist_mm_min_max"), arm_part_contact_ticks=r.get("arm_part_contact_ticks"))
        if r.get("pass"):
            return True, None, None, out
        if v.get("max_center_offset_frac") is None or v["max_center_offset_frac"] > 0.15:
            return False, "mode_fail_view_out_of_frame", f"offset {v.get('max_center_offset_frac')}", out
        return False, "mode_fail_view_contact", f"{r.get('arm_part_contact_ticks')} contact ticks", out
    out = dict(final_xy_error_mm=r.get("final_xy_error_mm"), up_face_change_deg=r.get("up_face_change_deg"),
               target_disp_mm=r.get("target_disp_mm"), push_len_mm=r.get("push_len_mm"), push_plan=r.get("push_plan"),
               neighbours_max_mm=(r.get("neighbours") or {}).get("final_disp_mm_max"))
    if r.get("pass"):
        return True, None, None, out
    xy = r.get("final_xy_error_mm")
    if xy is None or xy > 8:
        return False, "mode_fail_push_xy", f"xy {xy}", out
    if (r.get("up_face_change_deg") or 0) > 5:
        return False, "mode_fail_push_tilt", f"face change {r.get('up_face_change_deg')}", out
    return False, "mode_fail_push_grasp", "jaws not closed at end", out


def _mode_check(cmd, r):
    """Per-command success = command achieved (Matt, 2026-12-18): GRASP held off its support with no slip over the hold
    (picked AND in-jaw drift <= 2 mm; clearance is a metric); VIEW centred (<= 0.15) and nothing touched; PUSH at the goal
    (xy <= 8 mm) without grasping (jaws closed; up-face change is a metric). Neighbour disturbance, clearance and arm-caused
    ejection are recorded, never gated. Returns (ok, failure, detail, outcome)."""
    if cmd == "grasp":
        g = r.get("grasp_hold") or {}
        out = dict(picked=r.get("picked"), lift_mm=r.get("lift_mm"), grasp_pass=r.get("grasp_pass"), **g)
        if not r.get("picked"):
            return False, "mode_fail_grasp_not_lifted", f"lift {r.get('lift_mm')}", out
        if g.get("drift_mm") is None or g["drift_mm"] > 2:
            return False, "mode_fail_grasp_slip", f"in-jaw drift {g.get('drift_mm')} mm", out
        return True, None, None, out
    if cmd == "view":
        v = r.get("view") or {}
        out = dict(max_center_offset_frac=v.get("max_center_offset_frac"), hold_ticks=v.get("hold_ticks"),
                   dist_mm_min_max=v.get("dist_mm_min_max"), arm_part_contact_ticks=r.get("arm_part_contact_ticks"))
        if v.get("max_center_offset_frac") is None or v["max_center_offset_frac"] > 0.15:
            return False, "mode_fail_view_out_of_frame", f"offset {v.get('max_center_offset_frac')}", out
        if r.get("arm_part_contact_ticks"):
            return False, "mode_fail_view_contact", f"{r.get('arm_part_contact_ticks')} contact ticks", out
        return True, None, None, out
    out = dict(final_xy_error_mm=r.get("final_xy_error_mm"), up_face_change_deg=r.get("up_face_change_deg"),
               target_disp_mm=r.get("target_disp_mm"), push_len_mm=r.get("push_len_mm"), push_plan=r.get("push_plan"),
               jaws_closed_end=r.get("jaws_closed_end"), neighbours_max_mm=(r.get("neighbours") or {}).get("final_disp_mm_max"))
    xy = r.get("final_xy_error_mm")
    if xy is None or xy > 8:
        return False, "mode_fail_push_xy", f"xy {xy}", out
    if "jaws_closed_end" in r:
        return (True, None, None, out) if r["jaws_closed_end"] else (False, "mode_fail_push_grasp", "jaws open at end", out)
    # harness without jaws_closed_end: its pass also requires up-face change <= 5 deg (stricter than the ruling)
    return (True, None, None, out) if r.get("pass") else (False, "mode_fail_push_unconfirmed", "harness pass false; jaws state not recorded", out)


def _bs_order(pile, env):
    """Grasp/view candidate order in search mode: exactly dense_seq_bs's step-0 rule (uncovered parts with a grippable
    width, highest first) on the pile's initial state."""
    code = ("import sys,json,numpy as np;sys.path.insert(0,%r);import pile_pick,pick_plan;"
            "from pile_pick import shape_points,world_points,exposure,quat_rot;from pathlib import Path;"
            "pile=Path(%r);pj=json.loads((pile/'pile.json').read_text());"
            "tx=[(pile.parent/'pieces'/f\"{r['part_id']}.json\").read_text() for r in pj['plan']];"
            "locs=[shape_points(t) for t in tx];S=np.asarray(pj['final_poses_xyzwxyz'],float);wp=world_points(S,locs);c=[]\n"
            "for i in range(len(S)):\n"
            "  if exposure(i,wp,margin=0.003,depth=0.0)[0]: continue\n"
            "  R=quat_rot(S[i][3:]);k=int(np.argmax(np.abs(R[2,:])));e=np.ptp(locs[i],axis=0)\n"
            "  if any(e[x]<=pick_plan.MAX_GRASP_WIDTH for x in range(3) if x!=k): c.append((float(wp[i][:,2].max()),i,pj['plan'][i]['part_id']))\n"
            "print(json.dumps([[i,p] for _,i,p in sorted(c,reverse=True)]))") % (str(HP), str(pile))
    q = subprocess.run([a.python, "-c", code], env=env, capture_output=True, text=True, timeout=600)
    try:
        return [tuple(x) for x in json.loads(q.stdout.strip().splitlines()[-1])]
    except Exception:
        return []


def _base_search(cd, k, T, env):
    """Run the harness's per-target base-pose search; returns its JSON record (status ok / no_feasible_pose / error)."""
    f = cd / f"base{k}_t{T}.json"
    try:
        subprocess.run([a.python, str(HP / "base_search.py"), str(f)], env=dict(env, TARGET=str(T)),
                       capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return dict(status="base_search_timeout")
    return json.loads(f.read_text().strip().splitlines()[-1]) if f.exists() else dict(status="base_search_error")


def _targets(cmd, pile, cd, env):
    """Candidate (target, part, env-overrides) list for one command on the pile's INITIAL state (fresh world).
    In search mode, grasp/view overrides are the marker {"__search__": True}: run_single calls base_search per target."""
    if a.placement == "search" and cmd in ("grasp", "view"):
        return [(T, part, {"__search__": True}) for T, part in _bs_order(pile, env)]
    if cmd in ("push", "view"):
        n = a.push_tries if cmd == "push" else a.view_tries
        p = subprocess.run([a.python, str(HP / "push_try.py"), "scan", str(pile), str(max(n, 3))], env=env,
                           capture_output=True, text=True, timeout=600)
        (cd / "scan.log").write_text(p.stdout + p.stderr)
        rows = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
        if cmd == "push":
            return [(r["target"], r["part"], {}) for r in rows[:n]]
        # view: top parts from the same scan; placement = push_try's (pile yawed so the target is on the near edge
        # facing the robot, at R_TARGET 0.20 m), computed with the harness's own placement code
        out = []
        for r in rows[:n]:
            code = ("import sys,json,math,numpy as np;sys.path.insert(0,%r);import push_try as P,dense_tilt;"
                    "pj,PP,tx=P.load(%r);sh=[P.shape_points(t) for t in tx];wp=P.world_points(PP,sh);T=%d;"
                    "cen=np.vstack(wp)[:,:2].mean(0);p=wp[T][:,:2].mean(0);dv=p-cen;yaw=math.pi-math.atan2(dv[1],dv[0]);"
                    "Pr=dense_tilt._place_P(PP,yaw,np.zeros(2));wr=P.world_points(Pr,sh);cen=np.vstack(wr)[:,:2].mean(0);"
                    "p=wr[T][:,:2].mean(0);u=(p-cen)/max(np.linalg.norm(p-cen),1e-9);off=-0.20*u-p;"
                    "print(json.dumps([repr(math.degrees(yaw)),'%%.5f'%%off[0],'%%.5f'%%off[1]]))") % (str(HP), str(pile), r["target"])
            q = subprocess.run([a.python, "-c", code], env=env, capture_output=True, text=True, timeout=600)
            try:
                y, ox, oy = json.loads(q.stdout.strip().splitlines()[-1])
            except Exception:
                continue
            out.append((r["target"], r["part"], dict(PILE_YAW_DEG=y, OFFX=ox, OFFY=oy)))
        return out
    plan_f = cd / "plan.jsonl"
    p = subprocess.run([a.python, str(HP / "dense_fixed.py"), str(plan_f)], env=env, capture_output=True, text=True, timeout=1800)
    (cd / "plan.log").write_text(p.stdout + p.stderr)
    if not plan_f.exists():
        return []
    plan = json.loads(plan_f.read_text().splitlines()[-1])
    out = []
    for c in plan["ok"][: a.grasp_tries if cmd == "grasp" else a.view_tries]:
        o = dict(OFFX=repr(plan["OFFX"]), OFFY=repr(plan["OFFY"]), PILE_YAW_DEG=repr(plan["PILE_YAW_DEG"]))
        if cmd == "grasp":
            o.update(TILT_JSON=c["tilt_json"]) if c.get("tilt_json") else o.update(HEADING_IDX=str(c["heading_idx"]))
        out.append((c["target"], c["part"], o))
    return out


def run_single(cmd, pile, pd, batch, seed):
    """grasp / push / view on the pile's initial state: try candidates in order until one passes mode + verify gate.
    Every attempt gets a manifest line (command=cmd); failures are categorised (no_target, no_npz, mode_fail_*,
    verify_*). Recordings: pd/<cmd>/<cmd><k>_t<T>.npz (+ .log), verify_<k>_t<T>.json."""
    import numpy as np
    cd = pd / cmd; cd.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items()}
    env.update(ENV, PILE=str(pile))
    for k in ("START_POSES", "TARGET", "GOAL", "TILT_JSON", "HEADING_IDX", "CMD", "GRASP_ONLY", "EXCLUDE"):
        env.pop(k, None)
    if cmd in ("push", "view"):   # push_try / the view candidates choose the placement (target facing the robot)
        for k in ("PILE_YAW_DEG", "OFFX", "OFFY", "FIXED_OFFX", "FIXED_OFFY"):
            env.pop(k, None)
    if cmd == "push":
        env.update(PUSH_ENV)
    t0 = time.time()
    try:
        cands = _targets(cmd, pile, cd, env)
    except subprocess.TimeoutExpired:
        cands = []
    base = dict(command=cmd, pool=run["pool"], batch=batch, seed=seed, pile=str(pile), harness_commit=harness_commit,
                wheel=a.wheel, native_sha256=native, robot_sha256=robot_sha)
    if not cands:
        log(cmd, batch, seed, "no target")
        return [dict(base, step=0, target=None, part=None, npz=None, verified=False, failure="no_target",
                     detail=f"{cmd}: no candidate", outcome={}, wall_s=round(time.time() - t0, 1))]
    res = []
    n_try = {"grasp": a.grasp_tries, "view": a.view_tries, "push": a.push_tries}[cmd]; tries = searches = 0
    for k, (T, part, over) in enumerate(cands):
        if tries >= n_try:
            break
        if over.get("__search__"):
            if searches >= a.search_cap:
                break
            searches += 1
            bs = _base_search(cd, k, T, env)
            if bs.get("status") != "ok":   # no base pose makes this target feasible: recorded, not counted as a try
                res.append(dict(base, step=k, target=T, part=part, npz=None, verified=False,
                                failure="no_feasible_pose" if bs.get("status") == "no_feasible_pose" else bs.get("status"),
                                detail=json.dumps(bs.get("why_counts") or bs)[:300], outcome={}))
                continue
            keys = ("PILE_YAW_DEG", "OFFX", "OFFY") + (("TILT_JSON", "HEADING_IDX") if cmd == "grasp" else ())
            over = {kk: (bs[kk] if isinstance(bs[kk], str) else json.dumps(bs[kk]) if isinstance(bs[kk], (dict, list)) else repr(bs[kk]))
                    for kk in keys if bs.get(kk) is not None}   # exactly as dense_seq_bs passes them (strings verbatim)
        tries += 1
        npz = cd / f"{cmd}{k}_t{T}.npz"; e = dict(env, TARGET=str(T), **over)
        if cmd == "grasp":
            e["GRASP_ONLY"] = "1"; argv = [str(HP / "dense_run.py"), str(npz)]
        elif cmd == "view":
            e["CMD"] = "view"; argv = [str(HP / "dense_run.py"), str(npz)]
        else:
            argv = [str(HP / "push_try.py"), "run", str(pile), str(T), str(npz)]
        ta = time.time()
        try:
            with open(cd / f"{cmd}{k}_t{T}.log", "w") as fh:
                subprocess.run([a.python, "-u"] + argv, env=e, stdout=fh, stderr=subprocess.STDOUT, timeout=a.cmd_timeout_s)
        except subprocess.TimeoutExpired:
            pass
        m = dict(base, step=k, target=T, part=part, npz=str(npz) if npz.exists() else None, record_wall_s=round(time.time() - ta, 1))
        if not npz.exists():
            tail = (cd / f"{cmd}{k}_t{T}.log").read_text()[-400:]
            m.update(verified=False, failure="no_npz", detail=tail, outcome={}); res.append(m); continue
        r = json.loads(str(np.load(npz, allow_pickle=True)["result"]))
        re_ = r.get("env") or {}
        m.update(legophys_config=r.get("legophys_config"), env=re_, robot_sha256_recorded=r.get("robot_sha256"), sim_s=r.get("sim_s"),
                 base_pose=base_pose(r),
                 placement=dict(OFFX=re_.get("OFFX"), OFFY=re_.get("OFFY"), PILE_YAW_DEG=re_.get("PILE_YAW_DEG"), GOAL=re_.get("GOAL"),
                                TILT_JSON=re_.get("TILT_JSON"), HEADING_IDX=re_.get("HEADING_IDX"), START_POSES=None,
                                goal_pose=np.asarray(np.load(npz, allow_pickle=True)["goal"]).tolist()))
        ok, fail, detail, outc = _mode_check(cmd, r)
        m["outcome"] = outc
        if r.get("legophys_config") != config:
            m.update(verified=False, failure="verify_config_mismatch", detail="recording CONFIG != RUN CONFIG"); res.append(m); continue
        if not ok:
            m.update(verified=False, failure=fail, detail=detail); res.append(m); continue
        tv = time.time()
        v, fail, detail = verify(npz, cd / f"verify_{k}_t{T}.json", ENERGY_BLOCKS[cmd])
        m["energy_gate_blocks"] = ENERGY_BLOCKS[cmd]
        m.update(verify_wall_s=round(time.time() - tv, 1), verified=fail is None, failure=fail, detail=detail)
        if v:
            m["verify"] = {blk: {kk: v[blk].get(kk) for kk in ("dE_uJ", "W_arm_uJ", "system_excess_uJ", "excess_le_1uJ")}
                           for blk in ("energy_whole", "energy_transport_place")}
            m["verify"].update(replay_max_dev_mm=v["replay_max_dev_mm"], replay_frames=v["replay_frames_compared"],
                               ejection_flag=v["ejection_flag"], max_other_part_speed_m_s=v["max_other_part_speed_m_s"])
        res.append(m)
        log(cmd, batch, seed, "t", T, part, "verified" if m["verified"] else m["failure"])
        if m["verified"]:
            break
    return res


done_n = 0
for pile in piles:
    if a.max_piles and done_n >= a.max_piles:
        break
    batch, seed = pile.parent.parent.name, pile.parent.name
    pd = a.out / "piles" / batch / seed
    if (pd / "DONE.json").exists():
        continue
    if pd.exists():
        aside = pd.with_name(f"{seed}.partial-{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')}")
        pd.rename(aside); log("resume: kept interrupted", aside)
    pd.mkdir(parents=True)
    pj = json.loads((pile / "pile.json").read_text())
    n_parts = len(pj["plan"])
    env = dict(os.environ, **ENV, PILE=str(pile), MAX_PICKS=str(a.max_picks or n_parts), MAX_FAILS=str(a.max_fails))
    t0 = time.time(); stop = None
    log("pile", batch, seed, "parts", n_parts)
    try:
        if "place" not in CMDS:
            raise _SkipPlace
        with open(pd / "seq.log", "w") as fh:
            p = subprocess.run([a.python, "-u", str(HP / ("dense_seq_bs.py" if a.placement == "search" else "dense_seq.py")), str(pd)], env=env, stdout=fh,
                               stderr=subprocess.STDOUT, timeout=a.pile_timeout_s)
        if p.returncode != 0:
            stop = "seq_crash"
    except _SkipPlace:
        stop = "place_not_requested"
    except subprocess.TimeoutExpired:
        stop = "seq_timeout"
    seq_wall = time.time() - t0
    steps = [json.loads(l) for l in open(pd / "seq.jsonl")] if (pd / "seq.jsonl").exists() else []
    if stop is None:
        last = steps[-1] if steps else {}
        stop = (last["stop"] if last.get("stop") in ("no_feasible_target", "no_feasible_pose") else
                "max_picks" if len([s for s in steps if "target" in s]) >= int(env["MAX_PICKS"]) else "max_fails")
    trajs = []
    for s in steps:
        if "target" not in s:
            continue
        k, T = s["step"], s["target"]
        npz = pd / f"pick{k}_t{T}.npz"
        m = dict(command="place", pool=run["pool"], batch=batch, seed=seed, pile=str(pile), step=k, target=T, part=s.get("part"),
                 npz=str(npz) if npz.exists() else None, harness_commit=harness_commit, wheel=a.wheel,
                 native_sha256=native, robot_sha256=robot_sha, outcome={kk: s.get(kk) for kk in
                 ("placed", "picked", "xy_mm", "up_face_tilt", "release", "neighbours_gt1mm", "neighbours_max_mm", "wall_s")})
        if not npz.exists():
            m.update(verified=False, failure="no_npz", detail=s.get("status")); trajs.append(m); continue
        import numpy as np
        r = json.loads(str(np.load(npz, allow_pickle=True)["result"]))
        m.update(legophys_config=r.get("legophys_config"), env=r.get("env"), base_pose=base_pose(r),
                 placement=dict(OFFX=(r.get("env") or {}).get("OFFX"), OFFY=(r.get("env") or {}).get("OFFY"),
                                PILE_YAW_DEG=(r.get("env") or {}).get("PILE_YAW_DEG"), GOAL=(r.get("env") or {}).get("GOAL"),
                                TILT_JSON=(r.get("env") or {}).get("TILT_JSON"), HEADING_IDX=(r.get("env") or {}).get("HEADING_IDX"),
                                START_POSES=(r.get("env") or {}).get("START_POSES"), goal_pose=None),
                 robot_sha256_recorded=r.get("robot_sha256"), sim_s=r.get("sim_s"))
        if r.get("legophys_config") != config:
            m.update(verified=False, failure="verify_config_mismatch", detail="recording CONFIG != RUN CONFIG"); trajs.append(m); continue
        if not s.get("placed"):   # PLACE = grasped, then resting at the goal on a stable face (harness "placed")
            m.update(verified=False, failure="not_placed"); trajs.append(m); continue
        m["release_check"] = s.get("release")   # metric only (Matt 2026-12-18: clearance/disturbance do not gate)
        tv = time.time()
        v, fail, detail = verify(npz, pd / f"verify_{k}_t{T}.json", ENERGY_BLOCKS["place"])
        m["energy_gate_blocks"] = ENERGY_BLOCKS["place"]
        m.update(verify_wall_s=round(time.time() - tv, 1), verified=fail is None, failure=fail, detail=detail)
        if v:
            m["verify"] = {blk: {kk: v[blk].get(kk) for kk in ("dE_uJ", "W_arm_uJ", "system_excess_uJ", "excess_le_1uJ")}
                           for blk in ("energy_whole", "energy_transport_place")}
            m["verify"].update(replay_max_dev_mm=v["replay_max_dev_mm"], replay_frames=v["replay_frames_compared"],
                               ejection_flag=v["ejection_flag"], max_other_part_speed_m_s=v["max_other_part_speed_m_s"])
        trajs.append(m)
    for cmd in [c for c in CMDS if c != "place"]:
        trajs += run_single(cmd, pile, pd, batch, seed)
    with open(pd / "traj.jsonl", "w") as f:
        for m in trajs:
            f.write(json.dumps(m) + "\n")
    cnt = {}
    for m in trajs:
        key = (m["command"] + ":" if m.get("command") != "place" else "") + (m["failure"] or "verified")
        cnt[key] = cnt.get(key, 0) + 1
    summ = dict(batch=batch, seed=seed, parts=n_parts, attempts=len(trajs), verified=sum(1 for m in trajs if m.get("verified")),
                verified_by_command={c: sum(1 for m in trajs if m.get("verified") and m.get("command") == c) for c in CMDS},
                outcomes=cnt, stop=stop, seq_wall_s=round(seq_wall, 1), wall_s=round(time.time() - t0, 1))
    (pd / "DONE.json").write_text(json.dumps(summ, indent=1))
    with open(SUM, "a") as f:
        f.write(json.dumps(summ) + "\n")
    log("done", json.dumps(summ))
    done_n += 1
log("shard finished", SI, "/", SN, "piles this run", done_n)
