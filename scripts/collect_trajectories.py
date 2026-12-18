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
ap.add_argument("--placement", default="sparse", choices=["sparse", "dense"],
                help="sparse: FIXED_OFFX=0.22 FIXED_OFFY=0 PILE_YAW_DEG=0 (the pool's spawn frame); dense: dense_fixed PILE_CX centring")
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
ap.add_argument("--allow-ejection", action="store_true", help="do NOT reject ejection_flag (default: reject)")
ap.add_argument("--env", action="append", default=[], help="extra harness env K=V (recorded)")
a = ap.parse_args()

SI, SN = (int(x) for x in a.shard.split("/"))
HP = a.harness / "rust/legophys/grasp/pile_pick"
for f in ("dense_seq.py", "dense_verify.py", "dense_fixed.py", "dense_run.py", "pp_record.py"):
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
                       reject_ejection=not a.allow_ejection, release_ok=sorted(RELEASE_OK)), placement=a.placement)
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


def verify(npz: Path, vout: Path):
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
    for blk in a.energy_blocks.split(","):
        if not v[blk]["excess_le_1uJ"]:
            return v, "verify_energy", f"{blk} excess {v[blk]['system_excess_uJ']:.3f} uJ"
    if v["replay_max_dev_mm"] > a.replay_eps or v["replay_frames_compared"] == 0:
        return v, "verify_replay", f"replay dev {v['replay_max_dev_mm']} mm over {v['replay_frames_compared']} frames"
    if not a.allow_ejection and v["ejection_flag"]:
        return v, "verify_ejection", f"{v['max_speed_part']} {v['max_other_part_speed_m_s']:.3f} m/s"
    return v, None, None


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
        with open(pd / "seq.log", "w") as fh:
            p = subprocess.run([a.python, "-u", str(HP / "dense_seq.py"), str(pd)], env=env, stdout=fh,
                               stderr=subprocess.STDOUT, timeout=a.pile_timeout_s)
        if p.returncode != 0:
            stop = "seq_crash"
    except subprocess.TimeoutExpired:
        stop = "seq_timeout"
    seq_wall = time.time() - t0
    steps = [json.loads(l) for l in open(pd / "seq.jsonl")] if (pd / "seq.jsonl").exists() else []
    if stop is None:
        last = steps[-1] if steps else {}
        stop = ("no_feasible_target" if last.get("stop") == "no_feasible_target" else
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
        m.update(legophys_config=r.get("legophys_config"), env=r.get("env"),
                 placement=dict(OFFX=(r.get("env") or {}).get("OFFX"), OFFY=(r.get("env") or {}).get("OFFY"),
                                PILE_YAW_DEG=(r.get("env") or {}).get("PILE_YAW_DEG"), GOAL=(r.get("env") or {}).get("GOAL"),
                                TILT_JSON=(r.get("env") or {}).get("TILT_JSON"), HEADING_IDX=(r.get("env") or {}).get("HEADING_IDX"),
                                START_POSES=(r.get("env") or {}).get("START_POSES"), goal_pose=None),
                 robot_sha256_recorded=r.get("robot_sha256"), sim_s=r.get("sim_s"))
        if r.get("legophys_config") != config:
            m.update(verified=False, failure="verify_config_mismatch", detail="recording CONFIG != RUN CONFIG"); trajs.append(m); continue
        if not s.get("placed"):
            m.update(verified=False, failure="not_placed"); trajs.append(m); continue
        if s.get("release") not in RELEASE_OK:
            m.update(verified=False, failure="release_not_clear", detail=s.get("release")); trajs.append(m); continue
        tv = time.time()
        v, fail, detail = verify(npz, pd / f"verify_{k}_t{T}.json")
        m.update(verify_wall_s=round(time.time() - tv, 1), verified=fail is None, failure=fail, detail=detail)
        if v:
            m["verify"] = {blk: {kk: v[blk].get(kk) for kk in ("dE_uJ", "W_arm_uJ", "system_excess_uJ", "excess_le_1uJ")}
                           for blk in ("energy_whole", "energy_transport_place")}
            m["verify"].update(replay_max_dev_mm=v["replay_max_dev_mm"], replay_frames=v["replay_frames_compared"],
                               ejection_flag=v["ejection_flag"], max_other_part_speed_m_s=v["max_other_part_speed_m_s"])
        trajs.append(m)
    with open(pd / "traj.jsonl", "w") as f:
        for m in trajs:
            f.write(json.dumps(m) + "\n")
    cnt = {}
    for m in trajs:
        cnt[m["failure"] or "verified"] = cnt.get(m["failure"] or "verified", 0) + 1
    summ = dict(batch=batch, seed=seed, parts=n_parts, attempts=len(trajs), verified=cnt.get("verified", 0),
                outcomes=cnt, stop=stop, seq_wall_s=round(seq_wall, 1), wall_s=round(time.time() - t0, 1))
    (pd / "DONE.json").write_text(json.dumps(summ, indent=1))
    with open(SUM, "a") as f:
        f.write(json.dumps(summ) + "\n")
    log("done", json.dumps(summ))
    done_n += 1
log("shard finished", SI, "/", SN, "piles this run", done_n)
