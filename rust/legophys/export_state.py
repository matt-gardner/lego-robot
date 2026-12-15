"""Export a pile state in the fast-test helper's build-independent format:
{"source_snapshot","native_sha256","tick","pile_dir","target","bodies":[{"id","name",
"manifest_path","manifest_sha256","pose_xyz_wxyz","vel"}]} for ALL bodies, plus the
target's current solver rows (diagnostic, build-specific).
usage: export_state.py PILE_DIR SNAPSHOT NATIVE_SHA TARGET OUT.json"""
import json, sys, hashlib
from pathlib import Path
import legophys as l
d = Path(sys.argv[1]); snap = Path(sys.argv[2]); want = sys.argv[3]; tgt = int(sys.argv[4]); out = Path(sys.argv[5])
assert hashlib.sha256(Path(l._native.__file__).read_bytes()).hexdigest() == want
pile = json.loads((d / 'pile.json').read_text()); pieces = d.parent / 'pieces'
w = l.World.from_catalog_part((pieces / f"{pile['plan'][0]['part_id']}.json").read_text(), xyz=[0, 0, .1], wxyz=[1, 0, 0, 0])
w.reset(snap.read_bytes())
P = w.poses(); V = w.velocities(); MP = w.body_mass_properties()
bodies = []
for i, (r, p, v) in enumerate(zip(pile['plan'], P, V), start=1):
    mpath = pieces / f"{r['part_id']}.json"
    bodies.append(dict(id=i, name=MP[i - 1]['name'], part_id=r['part_id'], manifest_path=str(mpath),
                       manifest_sha256=hashlib.sha256(mpath.read_bytes()).hexdigest(), pose_xyz_wxyz=list(p), vel=list(v)))
w.step(1)
rows = [dict(pair=r['pair'], subshapes=r['subshapes'], gap_m=r['signed_gap_m'], solver_eligible=r['solver_eligible'],
             normal_body1=r['normal_body1'], point_body1_m=r['point_body1_m'], point_body2_m=r['point_body2_m'],
             impulse_world_ns=r['solver_impulse_world_ns'])
        for r in w.cached_pile_contact_geometry() if tgt in r['pair']]
out.write_text(json.dumps(dict(source_snapshot=str(snap), snapshot_sha256=hashlib.sha256(snap.read_bytes()).hexdigest(),
                               native_sha256=want, tick=w.tick - 1, pile_dir=str(d), target=tgt, bodies=bodies,
                               target_rows_after_one_step=rows), indent=1))
print('bodies', len(bodies), 'target rows', len(rows), 'eligible', sum(r['solver_eligible'] for r in rows))
