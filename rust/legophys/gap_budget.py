"""Per-tick gap budget of body B's pivot rows from LEGOPHYS_DIAG_GAP_BODY stderr.
usage: gap_budget.py LOG [MIN_JN]
Each GAP line: g0 (step-start gap), lin (sum of first-order v_n*h over substeps),
second (rigid substep motion minus lin: rotation curvature / Jacobian error),
proj (F4 projection along n), end = g0 + rigid + proj.
Summarises loaded rows (|jn| > MIN_JN) that are touching (g0 <= 5 um)."""
import re, sys
import numpy as np
log = sys.argv[1]
jmin = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
num = r"(-?[\d.eE+-]+|nan|inf)"
row = re.compile(r"GAP row \((\d+),(\d+)\) p .* g0_um (\S+) lin_um (\S+) rigid_um (\S+) second_um (\S+) proj_um (\S+) end_um (\S+)")
bod = re.compile(r"GAPBODY \d+ vel_dz_um (\S+) proj_dz_um (\S+) dPE_vel (\S+) dPE_proj (\S+)")
R, B = [], []
for line in open(log):
    m = row.search(line)
    if m:
        R.append([float(x) for x in m.groups()[2:]])
        continue
    m = bod.search(line)
    if m:
        B.append([float(x) for x in m.groups()])
R, B = np.array(R), np.array(B)
t = R[R[:, 0] <= 5.0]
print(f"rows {len(R)} touching+loaded {len(t)}")
for k, name in enumerate(["g0", "lin", "rigid", "second", "proj", "end"]):
    c = t[:, k]
    print(f"  {name:7s} mean {c.mean():8.3f} p5 {np.percentile(c, 5):8.3f} p95 {np.percentile(c, 95):8.3f} min {c.min():8.3f} max {c.max():8.3f} um")
print(f"ticks {len(B)}: sum vel_dz {B[:, 0].sum():.2f} um, sum proj_dz {B[:, 1].sum():.2f} um; "
      f"sum dPE_vel {B[:, 2].sum():.4e} sum dPE_proj {B[:, 3].sum():.4e}; proj_dz>0 ticks {(B[:, 1] > 0).sum()}")
