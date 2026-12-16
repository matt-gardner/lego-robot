"""Print a phase table from a bench child JSON line (LEGOPHYS_PROFILE_NARROW=1) on stdin."""
import json, sys

for line in sys.stdin:
    r = json.loads(line)
    p = r.get("profile") or {}
    st = p.get("stages", {})
    tot = st.get("step_total", {}).get("wall_s") or 1e-9
    ticks = st.get("step_total", {}).get("calls") or 1
    print(f"{r['scenario']}: {r.get('ms_per_tick', 0):.2f} ms/tick wall, rows/tick {p.get('solver_rows', 0)/ticks:.0f}, "
          f"pairs/tick {p.get('candidate_pairs', 0)/ticks:.0f}, sweeps/tick {p.get('sweeps', 0)/ticks:.0f}, "
          f"islands/tick {p.get('islands', 0)/ticks:.1f}, largest-island rows/tick {p.get('largest_island_rows', 0)/ticks:.0f}, "
          f"hash {r.get('hash', '')[:12]}")
    for k, v in st.items():
        if v["calls"]:
            print(f"  {k:24s} {v['wall_s']/ticks*1e3:8.3f} ms/tick {v['wall_s']/tot*100:6.1f}%  calls/tick {v['calls']/ticks:8.1f}")
