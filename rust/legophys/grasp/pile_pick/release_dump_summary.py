"""Summarise a pp_record DIAG_RELEASE dump (OUT.npz.release.json): per phase, arm<->target contact rows in the
fixed-jaw (link 4) frame, normal families, total force, and the part pose in the finger frame.
usage: release_dump_summary.py DUMP.json"""
import json, sys
import numpy as np

log = json.load(open(sys.argv[1]))
print("link_names:", log[0]["link_names"])
print(f"{len(log)} samples; phases:", sorted({e['phase'] for e in log}, key=lambda p: [e['phase'] for e in log].index(p)))


def show(e, label):
    rows = e["rows"]
    print(f"\n== {label}: t={e['t']:.3f} phase={e['phase']} grip={e['grip']:.3f} tilt={e['part_up_tilt_deg']:.1f} deg"
          f"  part@finger(mm)={np.round(e['part_in_finger_pos_mm'], 2).tolist()}  arm_contacts={e['arm_contacts']}")
    if not rows:
        print("   (no ledger rows)")
        return
    W = np.array([r["force_n"] for r in rows])
    N = np.array([r["n_world"] for r in rows])
    fam = {}
    for r in rows:
        k = (r["link"], tuple(np.round(r["n_world"], 1)))
        fam.setdefault(k, []).append(r)
    print(f"   rows={len(rows)} total|F|={W.sum():.4f} N  (part weight? see mass)  net F_world={np.round((N * W[:, None]).sum(0), 4).tolist()}")
    for (lk, n), rs in sorted(fam.items(), key=lambda kv: -sum(r['force_n'] for r in kv[1])):
        pf = np.array([r["p_finger_mm"] for r in rs]); pp = np.array([r["p_part_mm"] for r in rs])
        print(f"   link {lk} n_world~{list(n)} n_finger~{np.round(np.mean([r['n_finger'] for r in rs], 0), 2).tolist()}"
              f" n_part~{np.round(np.mean([r['n_part'] for r in rs], 0), 2).tolist()} x{len(rs)}"
              f" F={sum(r['force_n'] for r in rs):.4f} N gap[{min(r['gap_mm'] for r in rs):.3f},{max(r['gap_mm'] for r in rs):.3f}]mm")
        print(f"      p_finger_mm min {np.round(pf.min(0), 2).tolist()} max {np.round(pf.max(0), 2).tolist()}")
        print(f"      p_part_mm   min {np.round(pp.min(0), 2).tolist()} max {np.round(pp.max(0), 2).tolist()}")


ph = [e["phase"] for e in log]
first = {p: ph.index(p) for p in dict.fromkeys(ph)}
last = {p: len(ph) - 1 - ph[::-1].index(p) for p in dict.fromkeys(ph)}
show(log[first["release"]], "release start")
show(log[last["release"]], "release end")
if "release_check" in last:
    show(log[last["release_check"]], "release_check end")
show(log[-1], "final rest")
# angle between the two strongest upward normal families at rest
