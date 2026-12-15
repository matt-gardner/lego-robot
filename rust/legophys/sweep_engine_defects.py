"""Relative A/B sweep (own procedure, NOT the catalog worker's harness): every failing
orientation from engine-defects-f3f2f1.json is dropped from z = upright_z + collision radius
for 10 s, then max linear/angular speed is measured over the last 1.25 s.
usage: sweep_engine_defects.py OUT.jsonl"""
import json, math, sys, time
import legophys as l
T = '/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/triage/engine-defects-f3f2f1.json'
ROT = {'tip_x_90': ([1, 0, 0], 90), 'tip_y_90': ([0, 1, 0], 90), 'tip_xy_45': ([1, 1, 0], 45)}
def quat(axis, deg):
    n = math.sqrt(sum(a * a for a in axis)); s = math.sin(math.radians(deg) / 2)
    return [math.cos(math.radians(deg) / 2)] + [a / n * s for a in axis]
out = open(sys.argv[1], 'x')
for row in json.load(open(T)):
    r2 = json.load(open(row['results2']))
    text = open(row['manifest']).read()
    z0 = r2['repro']['upright']['start_xyz'][2]
    for f in row['failures']:
        o = f['orientation']
        rec = dict(part=row['part_id'], orientation=o, engine=l.__version__)
        if o not in ROT:
            rec['skipped'] = 'unknown orientation'; out.write(json.dumps(rec) + '\n'); continue
        try:
            t0 = time.time()
            w = l.World.from_catalog_part(text, xyz=[0, 0, 0.0], wxyz=[1, 0, 0, 0])
            rad = w.body_mass_properties()[0]['collision_radius_m']
            w = l.World.from_catalog_part(text, xyz=[0, 0, z0 + rad], wxyz=quat(*ROT[o]))
            w.step(4375)
            lin = ang = 0.
            for _ in range(625):
                w.step(1); v = w.velocities()[0]
                lin = max(lin, math.hypot(*v[:3])); ang = max(ang, math.hypot(*v[3:]))
            rec.update(lin_mm_s=lin * 1e3, ang_rad_s=ang, z=w.poses()[0][2], seconds=round(time.time() - t0, 1))
        except Exception as e:
            rec['error'] = repr(e)
        out.write(json.dumps(rec) + '\n'); out.flush()
