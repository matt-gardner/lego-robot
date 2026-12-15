"""Find the onset of a body's ejection in a cold replay: per-chunk speed of a target
part and its deepest contacts around the jump. Native only."""
import json
import sys
from pathlib import Path

import numpy as np
import legophys

sys.path.insert(0, str(Path(__file__).parent))
import build_large_catalog_piles as b  # noqa: E402

pile_json, pieces, target_part = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
speed_jump = float(sys.argv[4]) if len(sys.argv) > 4 else .3  # m/s
pile = json.loads(pile_json.read_text())
raw, listing, parts, native, _ = b.load_list(pile["pile_eligible_list"]["path"], pieces_dir=pieces, engine_override=True)
plan = pile["plan"]
order = sorted(range(len(plan)), key=lambda i: (plan[i]["spawn_time_s"], i))
tgt = [i for i in range(len(plan)) if plan[i]["part_id"] == target_part][0]
w, ids, k = None, {}, 0
name = {}
log = []
T = pile["simulated_s"]
prev_contacts = None
while True:
    while k < len(order) and (w is None or plan[order[k]]["spawn_time_s"] <= w.time + 1e-9):
        i = order[k]
        t = parts[plan[i]["part_id"]]["text"]
        if w is None:
            w = legophys.World.from_catalog_part(t, xyz=plan[i]["spawn_xyz_m"], wxyz=plan[i]["spawn_wxyz"])
            ids[i] = 1
        else:
            ids[i] = w.add_catalog_part(t, plan[i]["spawn_xyz_m"], plan[i]["spawn_wxyz"])
        name[ids[i]] = plan[i]["part_id"]
        k += 1
    if w.time >= T:
        break
    if len(sys.argv) > 5 and str(w.tick) in sys.argv[5].split(","):
        out = Path(sys.argv[6]) / f"pre-onset-tick{w.tick}.snapshot" if Path(sys.argv[6]).is_dir() else Path(sys.argv[6])
        out.write_bytes(bytes(w.save()))
        (out.with_suffix(".json")).write_text(json.dumps({"saved_snapshot_at_tick": w.tick, "path": str(out), "engine_native": native,
                          "target_internal_id": ids.get(tgt), "names": {str(k_): v_ for k_, v_ in name.items()},
                          "poses": [list(p) for p in w.poses()], "velocities": [list(v) for v in w.velocities()]}))
        print("saved", out, flush=True)
        if w.tick == max(int(x) for x in sys.argv[5].split(",")):
            sys.exit(0)
    contacts_before = w.current_contacts() if tgt in ids else None
    w.step(1)
    if tgt in ids:
        v = np.asarray(w.velocities()[ids[tgt] - 1])
        sp = float(np.linalg.norm(v[:3]))
        if sp > speed_jump:
            mine = sorted([c for c in contacts_before if ids[tgt] in c[:2]], key=lambda c: c[2])
            after = sorted([c for c in w.current_contacts() if ids[tgt] in c[:2]], key=lambda c: c[2])
            fmt = lambda cs: [[name.get(a, "table"), name.get(b_, "table"), round(g * 1e3, 4)] for a, b_, g in cs[:6]]
            print(json.dumps({"engine_native": native, "target": target_part, "target_internal_id": ids[tgt],
                              "onset_time_s": w.time, "tick": w.tick, "speed_m_s": sp, "angvel": v[3:].tolist(),
                              "contacts_before_step": fmt(mine), "contacts_after_step": fmt(after),
                              "pose_after": list(w.poses()[ids[tgt] - 1])}, indent=1))
            sys.exit(0)
print(json.dumps({"no_onset_found": True, "threshold_m_s": speed_jump}))
