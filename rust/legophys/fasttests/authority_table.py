"""Write AUTHORITY.md: per-scene oracle authority + docstring. usage: python authority_table.py"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scenes

RULES = """
## Gate rules (coordinator decisions)

### generation_v22_s3/s4/s6_30parts: GROSS gate, settled is report-only
These three seeds were selected to catch GROSS formulation failures: rapier mode cd400bf produced 1–2.7 mm
overlaps on them. The gate is: finite, deepest overlap <= 1 mm, on the table region, no part below the table, and
no hard_motion. The generator's `settled` check is reported (`settled`, `settle_worst_path_mm`) but does not gate.
Reason: a marginal settle miss on an end state that Lego-scale Rapier also moves is chaos, not the defect these
scenes were picked for. Settle rate is judged by the `generation_sample_*` counts and by pile runs.

| scene | 6fd0d59 settle_worst_path_mm (limit 0.1, report-only) | gross gate |
|---|---|---|
| generation_v22_s3_30parts | 0.000001 | PASS |
| generation_v22_s4_30parts | 0.003 | PASS |
| generation_v22_s6_30parts | **0.140 (not settled)** | PASS |

### 0.6.8 hard cases (41584d2, bit-identical generator reruns, portable poses + velocities)
- `hard068_v22s225_1126pt0_formation`: **GATE**. The 1126pt0 wedge into the 6881a rib must not form; the run starts
  from tick 5405 (10.81 s), just after 1126pt0 spawns. Reference (worst / final mm): d4d7cdd 1.83 / 1.61, ecb9252
  1.81 / 1.60, 6fd0d59 0.23 / 0.005. Needs `set_velocities`; otherwise SKIP.
- `hard068_v22s225_1126pt0_wedged`: **report-only TARGET**. Depenetrate an existing 1.5 mm thin-rib wedge
  (tick 6835). 6fd0d59 still fails at 1.6 mm.
- `hard068_v12s6_annular_phantom_41539`: **GATE**. Single-tick phantom table↔41539 overlap from
  native-annular-finite-search (41584d2 42 mm, 0.6.7 25 mm, 6fd0d59 0.016 mm).
- `hard068_v22s259_19727_ejection_warm`: **report-only, warm-only** 0.6.8 regression record. 19727 is thrown off
  the table; this reproduces only from the 41584d2 snapshot (warm-start impulses) and SKIPs on every other build.
"""

rows = ["# Oracle authority per scene", "",
        "What each verdict rests on: **analytic** (closed form / exact LP), **rapier-held** (Lego-scale Rapier, "
        "geometry fidelity <= 5 um, holds or separates the identical scene), **invariant** (engine-independent bound "
        "or bit identity), **legophys-only** (legophys's own acceptance, no external reference), **report-only**.", "",
        "| scene | authority | what it checks |", "|---|---|---|"]
for n, (fn, tags) in scenes.SCENES.items():
    doc = " ".join((fn.__doc__ or "").split())
    rows.append(f"| {n} | {scenes.authority(n, tags)} | {doc[:220]} |")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "AUTHORITY.md"), "w").write("\n".join(rows) + "\n" + RULES)
print(len(scenes.SCENES), "scenes")
