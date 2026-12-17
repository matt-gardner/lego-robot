"""Triage remaining engine_defect parts: resting contact kinds, shape kinds, mass,
residual linear/angular speed and rolling vs rocking, for each failing case.
Usage: WHEEL_DIR=<unpacked> NATIVE=<sha prefix> python triage_engine_defects.py OUT.json"""
import json, glob, math, os, sys
import numpy as np
sys.path.insert(0, os.environ['WHEEL_DIR'])
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import legophys
from so101 import rust_catalog_general as G

ROOT = '/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277'
NATIVE = os.environ.get('NATIVE', '73ed8d4f')
TABLE = -.003
Q = {'upright': [1, 0, 0, 0], 'tip_x_90': [math.cos(math.pi/4), math.sin(math.pi/4), 0, 0],
     'tip_y_90': [math.cos(math.pi/4), 0, math.sin(math.pi/4), 0],
     'tip_xy_45': [0.8535534, 0.3535534, 0.3535534, -0.1464466]}


def rotvec(q0, q1):
    """axis-angle of q1 * conj(q0) (wxyz)"""
    w0, x0, y0, z0 = q0; w1, x1, y1, z1 = q1
    c = np.array([w0, -x0, -y0, -z0])
    w = w1*c[0]-x1*c[1]-y1*c[2]-z1*c[3]
    v = np.array([w1*c[1]+x1*c[0]+y1*c[3]-z1*c[2], w1*c[2]-x1*c[3]+y1*c[0]+z1*c[1], w1*c[3]+x1*c[2]-y1*c[1]+z1*c[0]])
    if w < 0: w, v = -w, -v
    s = np.linalg.norm(v)
    return v*(2*math.atan2(s, w)/s) if s > 1e-15 else v*2


def run(text, m, clouds, name, steps):
    cloud = np.vstack(clouds)
    q = Q[name]; R = G._rot(q)
    z0 = float((cloud @ R.T)[:, 2].min())
    w = legophys.World.from_catalog_part(text, xyz=[0., 0., TABLE-z0+.004], wxyz=q)
    dt_steps = 25; hist = []
    for _ in range(0, steps, dt_steps):
        w.step(dt_steps); hist.append(np.asarray(w.poses()[0], float))
    T = 2.0 if name == 'upright' else 2.0   # seconds per 1000 steps (2 ms step)
    dt = dt_steps*2e-3
    tail = hist[-25:]   # last 1.25 s
    com = np.asarray(m['inertial']['center_of_mass_m'])
    def comw(p): return G._rot(p[3:]) @ com + p[:3]
    lin = [np.linalg.norm(comw(b)-comw(a))/dt for a, b in zip(tail, tail[1:])]
    om = [rotvec(a[3:], b[3:])/dt for a, b in zip(tail, tail[1:])]
    angs = [float(np.linalg.norm(o)) for o in om]
    # rocking: dominant angular axis flips sign; rolling: consistent sign + COM travel
    mean_ax = np.sum(om, axis=0); mean_ax = mean_ax/(np.linalg.norm(mean_ax)+1e-30)
    proj = np.array([o @ mean_ax for o in om])
    flips = int(np.sum(np.sign(proj[1:]) != np.sign(proj[:-1])))
    travel = float(np.linalg.norm(comw(tail[-1])[:2]-comw(tail[0])[:2]))
    net_rot = float(np.linalg.norm(rotvec(tail[0][3:], tail[-1][3:])))
    if max(angs) < 1e-3 and max(lin) < 1e-4: mode = 'still_but_unsettled'
    elif flips >= 2 and net_rot < 0.05: mode = 'rocking'
    elif travel > 1e-3 or net_rot > 0.3: mode = 'rolling' if net_rot > 0.3 else 'sliding'
    else: mode = 'jitter'
    fp = tail[-1]; Rf = G._rot(fp[3:])
    contact = []
    for i, (s, c) in enumerate(zip(m['shapes'], clouds)):
        if float((c @ Rf.T)[:, 2].min()+fp[2]) < TABLE+3e-4:
            contact.append(s['kind'] + ('' if s['kind'] != 'convex_hull' else ''))
    round_kinds = {'cylinder', 'annular_tube', 'sphere', 'cone', 'rounded_cylinder'}
    return {'orientation': name, 'mode': mode, 'lin_speed_mm_s': round(float(np.mean(lin))*1e3, 3),
            'ang_speed_rad_s': round(float(np.mean(angs)), 4), 'sign_flips': flips,
            'com_travel_mm': round(travel*1e3, 3), 'net_rot_rad': round(net_rot, 4),
            'contact_kinds': sorted(set(contact)), 'round_contact': bool(set(contact) & round_kinds)}


def main(out):
    rows = []
    for f in sorted(glob.glob(f'{ROOT}/results2/*.json')):
        r = json.load(open(f))
        if NATIVE not in str(r.get('native_sha256')) or r.get('eligible') or r.get('failure_class') != 'engine_defect':
            continue
        m = json.load(open(r['rejected_manifest'])); text = json.dumps(m)
        clouds = [G.surface(s, 2e6, np.random.default_rng(1)) for s in m['shapes']]
        cases = []
        if not r['drop_settled']: cases.append(('upright', 1500))
        cases += [(t['orientation'], 2500) for t in r['tipped_settle'] if not t['passed']]
        kinds = {}
        for s in m['shapes']: kinds[s['kind']] = kinds.get(s['kind'], 0)+1
        row = {'part_id': r['part_id'], 'results2': f, 'manifest': r['rejected_manifest'],
               'mass_g': round(m['inertial']['mass_kg']*1e3, 3), 'shape_kinds': kinds,
               'failures': [run(text, m, clouds, n, s) for n, s in cases]}
        rows.append(row); print(row['part_id'], [(x['orientation'], x['mode'], x['contact_kinds']) for x in row['failures']], flush=True)
    json.dump(rows, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1])
