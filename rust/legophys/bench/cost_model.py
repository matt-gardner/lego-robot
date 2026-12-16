"""Per-tick solver cost model from bench.py profile runs (diagnostic; counters do not change physics).

    python3 rust/legophys/bench/cost_model.py --wheel W.whl [--wheel W2.whl] [--only rest88,gen80,armpush]
           [--env K=V ...] [--out DIR]

For each wheel x scenario, runs bench.py once with LEGOPHYS_PROFILE_NARROW=1 and reports:
  ms/tick, solve share, rows/tick, sweeps/tick, row updates/tick, ns per row update,
  zero-update fraction, islands/tick, largest-island row share, and the trajectory hash.
Cost model: solve_ms ~= row_updates/tick x ns/update. A convergence change shows up in sweeps/tick;
a per-row cost change shows up in ns/update. Writes DIR/cost_model.json and prints a markdown table.
"""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wheel", action="append", required=True)
    ap.add_argument("--only", default="rest88,gen80,armpush")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--out", default="/tmp/cost-model")
    a = ap.parse_args()
    rows = []
    for k, wheel in enumerate(a.wheel):
        out = os.path.join(a.out, f"w{k}")
        cmd = [sys.executable, os.path.join(HERE, "bench.py"), "--wheel", wheel, "--only", a.only, "--out", out,
               "--env", "LEGOPHYS_PROFILE_NARROW=1"] + sum((["--env", e] for e in a.env), [])
        subprocess.run(cmd, check=True, capture_output=True)
        for r in json.load(open(os.path.join(out, "report.json")))["rows"]:
            p = r.get("profile") or {}
            st = p.get("stages", {})
            ticks = r.get("ticks") or 1
            steps = st.get("step_total", {}).get("calls") or ticks
            solve = sum(st.get(s, {}).get("wall_s", 0.) for s in ("solve", "arm_solve_global", "arm_solve_local"))
            step = st.get("step_total", {}).get("wall_s", 0.) or 1e-12
            upd = p.get("row_updates", 0)
            rows.append({"wheel": os.path.basename(os.path.dirname(os.path.abspath(wheel))), "scenario": r["scenario"], "hash": r.get("hash", "")[:12],
                         "ms_per_tick": r.get("ms_per_tick"), "solve_share": solve / step,
                         "rows_per_tick": p.get("solver_rows", 0) / steps, "sweeps_per_tick": p.get("sweeps", 0) / steps,
                         "updates_per_tick": upd / steps, "ns_per_update": solve / upd * 1e9 if upd else None,
                         "zero_update_fraction": p.get("zero_delta_updates", 0) / upd if upd else None,
                         "islands_per_tick": p.get("islands", 0) / steps,
                         "largest_island_share": p.get("largest_island_rows", 0) / max(1, p.get("solver_rows", 0))})
    os.makedirs(a.out, exist_ok=True)
    json.dump({"env": a.env, "rows": rows}, open(os.path.join(a.out, "cost_model.json"), "w"), indent=1)
    cols = ["wheel", "scenario", "ms_per_tick", "solve_share", "rows_per_tick", "sweeps_per_tick", "ns_per_update",
            "zero_update_fraction", "islands_per_tick", "largest_island_share", "hash"]
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(f"{r[c]:.3g}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")


if __name__ == "__main__":
    main()
