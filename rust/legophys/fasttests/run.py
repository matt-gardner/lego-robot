#!/usr/bin/env python3
"""legophys fast physics suite runner.

  python3 rust/legophys/fasttests/run.py --wheel CANDIDATE.whl [--baseline BASELINE.whl]
         [--env LEGOPHYS_SOLVER=soft] [--baseline-env K=V] [-j 8] [--only substr,...] [--out DIR]

Each wheel is installed NON-editable (uv, --no-deps) into a cached venv keyed by the wheel sha256;
every scene runs in its own subprocess, records the loaded native .so path + sha256 and refuses
to run if the sha differs from the one measured at install. Prints a pass/fail table with the
baseline comparison and writes report.json + report.md into --out.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# Default baseline: legophys 0.6.13 release (main 2af634f, tag legophys-v0.6.13; wheel sha256 d84f614c, native 0648c157).
DEFAULT_BASELINE = os.environ.get("FASTTESTS_BASELINE") or (
    "/mnt/dockyard/lego-robot-data/outputs/legophys-0.6.13-release/wheels/"
    "legophys-0.6.13-cp312-cp312-manylinux_2_35_aarch64.whl")
CACHE = os.path.expanduser(os.environ.get("FASTTESTS_CACHE", "~/.cache/ft"))
DEPS = ["numpy>=1.26", "scipy>=1.11"]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def venv_for(wheel):
    wsha = sha256(wheel)
    venv = os.path.join(CACHE, "venv-" + wsha[:16])
    py = os.path.join(venv, "bin", "python")
    marker = os.path.join(venv, ".fasttests-wheel")
    if not os.path.exists(marker):
        subprocess.run(["uv", "venv", "-q", "--clear", "-p", "3.12", venv], check=True)
        env = dict(os.environ, VIRTUAL_ENV=venv)
        subprocess.run(["uv", "pip", "install", "-q", "--python", py, *DEPS], check=True, env=env)
        subprocess.run(["uv", "pip", "install", "-q", "--python", py, "--no-deps", "--reinstall", wheel],
                       check=True, env=env)
        with open(marker, "w") as f:
            f.write(wheel + "\n" + wsha + "\n")
    out = subprocess.run([py, "-c", "import legophys,hashlib;p=legophys._native.__file__;"
                          "print(p);print(hashlib.sha256(open(p,'rb').read()).hexdigest());print(legophys.__version__)"],
                         check=True, capture_output=True, text=True, cwd="/").stdout.split()
    if "site-packages" not in out[0]:
        sys.exit(f"{wheel}: legophys is not a non-editable site-packages install ({out[0]})")
    return {"wheel": os.path.abspath(wheel), "wheel_sha256": wsha, "python": py, "native_path": out[0],
            "native_sha256": out[1], "version": out[2]}


def ensure_oracle():
    exe = os.path.join(CACHE, "oracle-target", "release", "fasttests-oracle-rapier")
    subprocess.run(["cargo", "build", "-q", "--release", "--locked"], cwd=os.path.join(HERE, "oracle_rapier"),
                   env=dict(os.environ, CARGO_TARGET_DIR=os.path.join(CACHE, "oracle-target")), check=True,
                   capture_output=True)
    return exe


def scene_names():
    out = subprocess.run([sys.executable, "-c", "import scenes,json;print(json.dumps(list(scenes.SCENES)))"],
                         cwd=HERE, capture_output=True, text=True)
    if out.returncode == 0:
        return json.loads(out.stdout)
    return None


LONG_SCENES = {"push_pile_v4_0001_ramp_work_energy", "c80b4_s614_6565_long_window", "pile_s7_b71_3001p03_jitter_ensemble", "v13_s1074_warmonly_kick_ensemble", "v13_s988_warmonly_kick_ensemble", "triage_solver_s401_3846_kick_ensemble", "s110_squeeze_warm_snapshot_kick_ensemble", "v13_s1112_3068bp0h_settle_ensemble", "tile_s1003_sw8_4162p0a_ensemble", "creep_v12b_s745_2445_ensemble", "creep_v12h_s1238_u8040_ensemble", "v13_s1047_3001p05_settle_ensemble", "v13_s974_u8101_settle_ensemble", "v26_s536_2431pt6_tube_dropout_ensemble", "c80b4_s614_6565_creep", "b740_s758_u151_annular_dropout", "triage_solver_mid_s419_4162p0a",
               "s14_squeeze_launch_early"}  # n=20 ensemble gates: 6x the per-scene timeout


def run_scene(eng, name, extra_env, timeout):
    env = dict(os.environ, FASTTESTS_EXPECT_NATIVE=eng["native_sha256"], PYTHONDONTWRITEBYTECODE="1", **extra_env)
    t0 = time.time()
    try:
        p = subprocess.run([eng["python"], os.path.join(HERE, "worker.py"), name], capture_output=True, text=True,
                           env=env, timeout=timeout, cwd=HERE)
        line = [l for l in p.stdout.splitlines() if l.startswith("FASTTESTS_RESULT ")]
        if not line:
            return {"scene": name, "passed": False, "error": f"exit {p.returncode}: {p.stderr[-800:]}",
                    "wall_s": time.time() - t0}
        return json.loads(line[-1][len("FASTTESTS_RESULT "):])
    except subprocess.TimeoutExpired:
        return {"scene": name, "passed": False, "error": f"timeout {timeout}s", "wall_s": time.time() - t0}


def parse_env(items):
    return dict(i.split("=", 1) for i in items or [])


def nongating(r):
    a = (r or {}).get("authority", "")
    return a.startswith("report-only") or a.startswith("Coulomb-PHYSICAL")


def severity(r):
    """0 for PASS/SKIP/REPORT; log10(1 + metric/limit) for a FAIL (1 for 'must exceed' scenes); 10 for ERROR."""
    if r is None or r.get("skipped") or r.get("passed") or (nongating(r) and not r.get("error")):
        return 0.0
    if r.get("error"):
        return 10.0
    try:
        if "must exceed" in r.get("unit", ""):
            return 1.0
        import math
        return math.log10(1 + abs(float(r["metric"])) / float(r["limit"]))
    except Exception:
        return 1.0


def status(r):
    if r is None:
        return "-"
    if r.get("skipped"):
        return "SKIP"
    if r.get("error"):
        return "ERROR"
    if nongating(r):
        return "REPORT"
    return "PASS" if r["passed"] else "FAIL"


def fmt(r):
    if r is None or "metric" not in r:
        return ""
    return f"{r['metric']:.3g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wheel", required=True)
    ap.add_argument("--baseline", help="baseline wheel (default: the 0.6.12 release wheel)")
    ap.add_argument("--no-baseline", action="store_true", help="run the candidate only")
    ap.add_argument("--env", action="append", help="K=V for the candidate (e.g. LEGOPHYS_SOLVER=soft)")
    ap.add_argument("--baseline-env", action="append")
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--slow", action="store_true", help="also run 'slow' whole-pile scenes (~50 s each)")
    ap.add_argument("--release", action="store_true",
                    help="release-candidate tier: --slow plus 'release' scenes (n=20 ensembles); run only on release candidates")
    ap.add_argument("--oracle-cross", action="store_true",
                    help="run the Rapier oracle at the documented-usage cross-check config (lu 0.016, 300 Hz)")
    ap.add_argument("--only")
    ap.add_argument("--quick", action="store_true", help="iteration subset; run the full set before release")
    ap.add_argument("--quick-max", type=int, default=24)
    ap.add_argument("--timeout", type=float, default=240)
    ap.add_argument("--out")
    ap.add_argument("--static-env", choices=("0", "1"), default=os.environ.get("FASTTESTS_STATIC_ENV", "0"),
                    help="run-level env mode for ALL engines: 1 = truly static env (needs World.add_static_catalog_part "
                         "in every wheel; errors otherwise). Default 0 until a release ships the API.")
    a = ap.parse_args()

    t_start = time.time()
    if a.oracle_cross:
        os.environ["FASTTESTS_ORACLE_EXTRA"] = json.dumps({"length_unit": 0.016, "contact_hz": 300.0})
    ensure_oracle()
    engines = {"candidate": (venv_for(a.wheel), parse_env(a.env))}
    if a.baseline is None and not a.no_baseline and not os.path.exists(DEFAULT_BASELINE):
        print(f"WARNING: default baseline {DEFAULT_BASELINE} not found; running candidate only "
              "(set --baseline or FASTTESTS_BASELINE)", file=sys.stderr)
    if a.baseline is None and not a.no_baseline and os.path.exists(DEFAULT_BASELINE):
        a.baseline = DEFAULT_BASELINE
    if a.baseline:
        engines["baseline"] = (venv_for(a.baseline), parse_env(a.baseline_env))
    # Env mode is ONE run-level setting applied to every engine (coordinator): never compare static vs dynamic.
    for label, (eng, env) in engines.items():
        if "FASTTESTS_STATIC_ENV" in env:
            sys.exit(f"ERROR: FASTTESTS_STATIC_ENV is run-level; use --static-env {{0,1}}, not --env/--baseline-env ({label})")
        env["FASTTESTS_STATIC_ENV"] = a.static_env
    os.environ.pop("FASTTESTS_STATIC_ENV", None)
    if a.static_env == "1":
        for label, (eng, env) in engines.items():
            ok = subprocess.run([eng["python"], "-c", "import legophys,sys;sys.exit(0 if hasattr(legophys.World,'add_static_catalog_part') else 1)"],
                                cwd=HERE, capture_output=True).returncode == 0
            if not ok:
                sys.exit(f"ERROR: --static-env 1 but {label} wheel lacks World.add_static_catalog_part; "
                         "both engines must support it (use --static-env 0 or a static-capable baseline)")
    print(f"env mode: {'STATIC' if a.static_env == '1' else 'DYNAMIC'} (all engines)", file=sys.stderr)
    names = json.loads(subprocess.run([engines["candidate"][0]["python"], "-c",
                                       "import scenes,json;print(json.dumps([n for n,(f,t) in scenes.SCENES.items() "
                                       "if (%r or 'slow' not in t) and (%r or 'release' not in t)]))"
                                       % (bool(a.slow or a.release), bool(a.release))],
                                      cwd=HERE, capture_output=True, text=True, check=True).stdout)
    if a.only:
        keys = a.only.split(",")
        names = [n for n in names if any(k in n for k in keys)]
    if a.quick:
        # iteration subset: one representative per failure mode + all analytic friction/impact checks
        quick = ("incline_slide_35deg", "incline_stick_095cone", "thin_plate_drop_edge45", "stack_10",
                 "m1_ladder_088cone", "pressfit_3003_on_3003_rest", "tube_lying_on_table",
                 "arm_robot_only_identity", "s203_wedge_partner_dynamic", "s123_edge_plate_1126pt0",
                 "s110_squeeze_warm_snapshot", "generation_v22_s4_30parts")
        names = [n for n in names if n in quick or n.startswith("pile_")][: a.quick_max]
    jobs = {}
    with cf.ThreadPoolExecutor(a.j) as ex:
        for label, (eng, env) in engines.items():
            for n in names:
                jobs[(label, n)] = ex.submit(run_scene, eng, n, env, a.timeout * (6 if n in LONG_SCENES else 1))
        res = {k: f.result() for k, f in jobs.items()}

    # Aggregate gate (coordinator): generation_sample_v22_s1000..s1007 are chaotic single runs (SWEEP_AUDIT.md);
    # each is report-only and the 8-seed sample gates: fail if more than 2 seeds fail.
    gen = [n for n in names if n.startswith("generation_sample_v22_s")
           and res[("candidate", n)].get("authority", "").startswith("report-only per seed")]
    if gen:
        agg = "generation_sample_v22_aggregate"
        for label in engines:
            per = {n: res[(label, n)] for n in gen}
            fails = [n for n, r in per.items() if not r.get("skipped") and not r.get("error") and r.get("details", {}).get("sample_passed") is False]
            errs_ = [n for n, r in per.items() if r.get("error")]
            res[(label, agg)] = {"scene": agg, "authority": f"legophys-only ({len(gen)}-seed generator sample; fail if > 2 seeds fail; s1005 excluded: open-table)",
                                 "passed": len(fails) + len(errs_) <= 2, "metric": float(len(fails) + len(errs_)), "limit": 2.0,
                                 "unit": f"failed seeds of {len(gen)} (per-seed results are REPORT)",
                                 "details": {"failed": fails, "errors": errs_,
                                             "per_seed": {n: per[n].get("details", {}).get("failed") for n in gen}},
                                 "wall_s": sum(per[n].get("wall_s", 0) for n in gen)}
        names = names + [agg]

    rows = []
    for n in names:
        c = res[("candidate", n)]
        b = res.get(("baseline", n))
        change = ""
        if b is not None:
            sc, sb = status(c), status(b)
            change = "" if (sc == sb or "SKIP" in (sc, sb) or "REPORT" in (sc, sb)) else ("FIXED" if sc == "PASS" else ("REGRESSED" if sb == "PASS" else f"{sb}->{sc}"))
        rows.append((n, c.get("authority", "?").split(" ")[0], status(c), fmt(c), c.get("limit", ""), c.get("unit", ""),
                     status(b), fmt(b), change, c.get("wall_s", 0)))
    lines = []
    head = f"{'scene':34s} {'authority':14s} {'cand':6s} {'metric':>10s} {'limit':>8s} {'base':6s} {'metric':>10s} {'change':10s} {'s':>5s}  unit"
    lines.append(head)
    lines.append("-" * len(head))
    for n, auth, sc, mc, lim, unit, sb, mb, ch, wall in rows:
        lines.append(f"{n:34s} {auth:14s} {sc:6s} {mc:>10s} {str(lim):>8s} {sb:6s} {mb:>10s} {ch:10s} {wall:5.1f}  {unit}")
    npass = sum(r[2] == "PASS" for r in rows)
    nskip = sum(r[2] in ("SKIP", "REPORT") for r in rows)
    summary = f"candidate {npass}/{len(rows) - nskip} pass" + (f" ({nskip} SKIPPED/REPORT-only, not gating)" if nskip else "")
    summary += f" [severity {sum(severity(res[('candidate', n)]) for n in names):.1f}]"
    if a.baseline:
        summary += f"; baseline {sum(r[6] == 'PASS' for r in rows)}/{sum(r[6] not in ('SKIP', 'REPORT') for r in rows)}"
        summary += f" [severity {sum(severity(res.get(('baseline', n))) for n in names):.1f}]"
        summary += f"; regressed {sum(r[8] == 'REGRESSED' for r in rows)}, fixed {sum(r[8] == 'FIXED' for r in rows)}"
    summary += f"; wall {time.time() - t_start:.0f}s"
    lines.append(summary)
    for label, (eng, env) in engines.items():
        lines.append(f"{label}: {eng['version']} wheel {eng['wheel']} sha256 {eng['wheel_sha256'][:16]} "
                     f"native {eng['native_sha256']} env {env or '{}'}")
    errs = [(k, r["error"]) for k, r in res.items() if r.get("error")]
    for k, e in errs:
        lines.append(f"ERROR {k}: {e.strip().splitlines()[-1] if e.strip() else e}")
    text = "\n".join(lines)
    print(text)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump({"engines": {k: {"engine": v[0], "env": v[1]} for k, v in engines.items()},
                   "results": {f"{k[0]}/{k[1]}": r for k, r in res.items()}, "summary": summary},
                  open(os.path.join(a.out, "report.json"), "w"), indent=1)
        open(os.path.join(a.out, "report.md"), "w").write("```\n" + text + "\n```\n")
    sys.exit(0 if npass + nskip == len(rows) else 1)


if __name__ == "__main__":
    main()
