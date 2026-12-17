"""#260/#262 acceptance harness: import, 4 mm drop, two-copy stack.

Runs on whatever legophys is importable; reports a per-part failure (not a
crash) when the engine rejects a shape kind/field. Writes to a NEW output.
"""
import json, math, sys, hashlib
from pathlib import Path
import numpy as np

ROOT = Path('/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2')
FRAME = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]


def manifest(pid, part):
    I = part['inertial']
    T = np.asarray(I['tensor_kg_m2'])
    diag, axes = np.linalg.eigh(T)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    from scipy.spatial.transform import Rotation
    return {'schema': 'rust-catalog-part-v1', 'schema_version': 1, 'part_id': pid,
            'units': {'length': 'm', 'mass': 'kg', 'inertia': 'kg*m^2'},
            'frame': {'up': '+Z', 'handedness': 'right', 'metres_per_ldu': .0004, 'ldraw_to_body': FRAME},
            'inertial': {'mass_kg': I['mass_kg'], 'center_of_mass_m': I['center_of_mass_m'],
                         'principal_axes_wxyz': Rotation.from_matrix(axes).as_quat(scalar_first=True).tolist(),
                         'diagonal_kg_m2': diag.tolist(), 'model': 'nominal_ABS_primitives_260_not_measured'},
            'material': {'density_kg_m3': 1050., 'friction': .5, 'measured': False},
            'shapes': part['shapes'], 'provenance': {'candidate': '#260 primitives', 'commit': 'e4889b7'}}


def lowest_z(part):
    zs = []
    for s in part['shapes']:
        z = s['pose']['xyz'][2]
        if s['kind'] == 'convex_hull':
            zs.append(min(v[2] for v in s['vertices_m']))
        elif s['kind'] == 'box':
            zs.append(z-s['half_extents_m'][2])
        else:
            zs.append(z-s['half_length_m'])
    return min(zs)


def run(pid, part, legophys):
    m = json.dumps(manifest(pid, part))
    row = {'part_id': pid}
    table = -.003
    start = [0., 0., table-lowest_z(part)+.004]
    try:
        w = legophys.World.from_catalog_part(m, xyz=start, wxyz=[1, 0, 0, 0])
    except Exception as e:
        row.update(import_status='rejected', error=str(e)[:300])
        return row
    p = w.body_mass_properties()[0]
    row['import_status'] = 'passed'
    row['mass_honored'] = math.isclose(p['mass_kg'], part['inertial']['mass_kg'], rel_tol=1e-9)
    w.configure_settlement(1., max_motion_m=1e-4)
    for _ in range(0, 1500, 25):
        w.step(25)
    pose = np.asarray(w.poses()[0])
    st = w.settlement(criterion='path')
    row.update(drop_finite=bool(np.isfinite(pose).all()), drop_settled=bool(st['settled']),
               drop_final_z_m=float(pose[2]), drop_rest_height_error_m=float(pose[2]-start[2]+.004))
    # two-copy stack: second copy dropped 4 mm above the first's stud tops
    height = -lowest_z(part)  # body z=0 is the LDraw Y=0 top surface
    w2 = legophys.World.from_catalog_part(m, xyz=start, wxyz=[1, 0, 0, 0])
    top = [0., 0., start[2]+height+.004+.0016]
    w2.add_catalog_part(m, top, [1, 0, 0, 0])
    w2.configure_settlement(1., max_motion_m=1e-4)
    for _ in range(0, 1500, 25):
        w2.step(25)
    poses = np.asarray(w2.poses())
    row.update(stack_finite=bool(np.isfinite(poses).all()), stack_settled=bool(w2.settlement(criterion='path')['settled']),
               stack_seat_offset_m=float(poses[1][2]-poses[0][2]), stack_expected_seated_offset_m=height,
               stack_lateral_drift_m=float(np.linalg.norm(poses[1][:2]-poses[0][:2])))
    return row


if __name__ == '__main__':
    import legophys, legophys._native as native
    data = json.loads((ROOT/'simple-primitives-260/candidate-shapes.json').read_text())
    rows = [run(pid, part, legophys) for pid, part in data.items()]
    out = {'engine_version': legophys.__version__,
           'engine_binary_sha256': hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(), 'rows': rows}
    print(json.dumps(out, indent=1))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
