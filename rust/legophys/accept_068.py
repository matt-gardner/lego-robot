"""legophys 0.6.5 acceptance suite (frozen gates; one run per check; stop on unexpected error).

Usage:
  python accept_065.py --pkg DIR --native-sha SHA --version V --out OUTDIR [--test-binary BIN]

--pkg: directory containing the unpacked `legophys` package (wheel contents).
--test-binary: checkout-specific cfg(test) native binary, built with
  `cargo test --locked --offline --release --features python --lib --no-run`
  and RUSTFLAGS='-C link-arg=/usr/lib/aarch64-linux-gnu/libpython3.12.so'.
  It enables the arm 8+8-tick and N6 52-fixture bit guards; if it is omitted,
  those two checks are reported NOT RUN, and the suite cannot pass.

Gates are unchanged from their sources. Pile gates: path settlement over 1 s,
1e-4 m, plus deepest cold overlap <= 0.1 mm (the generator's
clean_overlap_le_0p1mm). Each check writes a record line to OUTDIR/results.jsonl.
"""
import argparse, hashlib, json, math, os, subprocess, sys, time, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path('/mnt/dockyard/lego-robot-data')
OUT = DATA / 'outputs'
B = OUT / 'physics-pile-defects-b'
ARM = OUT / 'physics-reference-suite-v1/arm-catalog-append-001'
N6_SHA = '5c1699d990ec91bcceca139b1d587e1b7a3ab6f685d022b287cb9a1a4f6b756f'
PILE_SEEDS = [  # fixed seeds, recorded plans (inputs only; no snapshots)
    DATA / 'lego-canonical/piles-rust-v4-064f3f2f1/failed_attempt_s10_0005',
    DATA / 'lego-canonical/piles-rust-v6-064f3f2f1/failed_attempt_s30_0001',
    DATA / 'lego-canonical/piles-rust-v6-064f3f2f1/failed_attempt_s30_0002',
]
CLEAN_OVERLAP_M = 1e-4


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run_script(args, env, timeout=900):
    r = subprocess.run([sys.executable, *map(str, args)], env=env, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', type=Path, required=True)
    ap.add_argument('--native-sha', required=True)
    ap.add_argument('--version', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--test-binary', type=Path)
    a = ap.parse_args()
    native = next((a.pkg / 'legophys').glob('_native*.so'))
    assert sha(native) == a.native_sha, 'native SHA mismatch BEFORE import'
    sys.path.insert(0, str(a.pkg))
    import legophys as l
    assert l.__version__ == a.version and Path(l._native.__file__).resolve() == native.resolve()
    assert 'mujoco' not in sys.modules
    a.out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONPATH=str(a.pkg))
    log = (a.out / 'results.jsonl').open('x')
    results = []

    def record(name, ok, report_only=None, **m):
        # report_only: reason string; the check is recorded but never gates.
        rec = dict(check=name, passed=bool(ok), **m)
        if report_only:
            rec['report_only'] = report_only
        results.append(rec); log.write(json.dumps(rec) + '\n'); log.flush()
        print(('REPORT ' if report_only else '') + ('PASS ' if ok else 'FAIL ') + name, json.dumps(m)[:300], flush=True)

    def settled_world(w, seconds):
        w.configure_settlement(1.0, 1e-4)
        w.step(round(seconds / w.dt))
        s = w.settlement('path')
        deepest = max([-g for *_, g in w.current_contacts()], default=0.)
        return s['settled'], s['worst_path_m'], deepest

    # 1. F1 box 11036 (own frozen script).
    rc, txt = run_script([HERE / 'reproduce_pile_rocking_f1.py', 'run', '--native', native, '--sha256', a.native_sha,
                          '--version', a.version, '--out', a.out / 'box11036'], env)
    res = json.loads((a.out / 'box11036/RESULT.json').read_text()) if rc == 0 else {}
    record('f1_box_11036', rc == 0 and all(res.get('declared_green_checks', {}).values()) and res.get('declared_green_checks'),
           checks=res.get('declared_green_checks'), last_1s=res.get('last_1s'))

    # 2. Cylinder energy repro (B), both cases: settle within 15 s.
    m = json.load(open(DATA / 'lego-canonical/piles-rust-v3/pieces/127.json'))
    s0 = m['shapes'][0]
    m['shapes'] = [{'kind': 'cylinder', 'pose': s0['pose'], 'radius_m': s0['outer_radius_m'], 'half_length_m': s0['half_length_m']}]
    h = math.sqrt(.5)
    for i, q in enumerate(([h, h, 0, 0], [0.69, 0.69, 0.2, 0.1])):
        n = math.sqrt(sum(x * x for x in q)); q = [x / n for x in q]
        w = l.World.from_catalog_part(json.dumps(m), xyz=[0, 0, 0.05], wxyz=q)
        w.step(5000)
        ok, path, deep = settled_world(w, 10.)
        record(f'cylinder_case{i}', ok and deep <= CLEAN_OVERLAP_M, worst_path_m=path, deepest_m=deep)

    # 3-5. B's F2/F3/F4 scripts with their own GREEN verdicts.
    for name, script, token in [('f2_tunnel', HERE / 'repro_f2_tunnel.py', 'GREEN'),
                                ('f2_regress', HERE / 'regress_f2_speculative.py', '"ok": true'),
                                ('f3_tube_table', B / 'f3_tube_table.py', 'GREEN'),
                                ('f4_stud_sink', B / 'repro_f4_stud_sink.py', 'GREEN')]:
        rc, txt = run_script([script], env)
        (a.out / f'{name}.txt').write_text(txt)
        record(name, rc == 0 and token in txt and 'RED' not in txt, tail=txt.strip().splitlines()[-1:] if txt else [])

    # 6. F4 load stacks: two boxes, top/bottom mass ratio 1, 10, 100 (density of top).
    base = json.loads((OUT / 'rust-catalog-v2/pile-eligible-277/manifests/186.json').read_text())
    def box(hx, hy, hz, rho):
        mm = json.loads(json.dumps(base))
        mm['shapes'] = [{'kind': 'box', 'pose': {'xyz': [0, 0, 0], 'quat': [1, 0, 0, 0]}, 'half_extents_m': [hx, hy, hz]}]
        mass = rho * 8 * hx * hy * hz
        mm['inertial'].update(mass_kg=mass, center_of_mass_m=[0, 0, 0], principal_axes_wxyz=[1, 0, 0, 0],
                              diagonal_kg_m2=[mass / 3 * (hy * hy + hz * hz), mass / 3 * (hx * hx + hz * hz), mass / 3 * (hx * hx + hy * hy)])
        return json.dumps(mm)
    for ratio in (1, 10, 100):
        w = l.World.from_catalog_part(box(.016, .008, .0016, 1050.), xyz=[0, 0, .0016], wxyz=[1, 0, 0, 0])
        w.add_catalog_part(box(.008, .008, .0016, 1050. * ratio), [0, 0, .0049], [1, 0, 0, 0])
        ok, path, deep = settled_world(w, 5.)
        record(f'f4_load_stack_ratio{ratio}', ok and deep <= CLEAN_OVERLAP_M, worst_path_m=path, deepest_m=deep)

    # 7. Data repro-005 static overlap (two cases, 5 s).
    rep = json.loads((OUT / 'pile-f4-static-repro-005/repro.json').read_text())
    for case in rep['cases']:
        bodies = sorted(case['bodies'], key=lambda b_: b_['order'])
        texts = []
        for b_ in bodies:
            t = Path(b_['manifest']).read_text(); assert hashlib.sha256(t.encode()).hexdigest() == b_['manifest_sha256']; texts.append(t)
        w = l.World.from_catalog_part(texts[0], xyz=bodies[0]['xyz'], wxyz=bodies[0]['wxyz'])
        w.add_catalog_part(texts[1], bodies[1]['xyz'], bodies[1]['wxyz'])
        ok, path, deep = settled_world(w, 5.)
        record('repro005_' + '+'.join(b_['part_id'] for b_ in bodies), ok and deep <= CLEAN_OVERLAP_M, worst_path_m=path, deepest_m=deep)

    # 8. Three fixed large pile seeds, replayed from recorded spawn plans.
    # REPORT-ONLY (coordinator ruling, 0.6.9): a recorded spawn plan is only
    # meaningful on the engine that recorded it; any trajectory change puts
    # spawns into occupied space (spawn_invalidated). The 0.1 mm spawn check
    # is kept unchanged. Pile acceptance for new physics is by fresh generator
    # piles that check their own spawn overlap (40-pile diagnostic, 80-pile).
    REPLAY_REPORT_ONLY = 'replay of another engine\'s spawn plan; fresh generator piles gate instead'
    for root in PILE_SEEDS:
        pile = json.loads((root / 'pile.json').read_text())
        plan = sorted(pile['plan'], key=lambda p: p['spawn_time_s'])
        pieces = root.parent / 'pieces'
        w = None; t0 = time.time(); invalid = None
        for p in plan:
            text = (pieces / f"{p['part_id']}.json").read_text()
            assert hashlib.sha256(text.encode()).hexdigest() == p['manifest_sha256']
            if w is not None and p['spawn_time_s'] > w.time:
                w.step(round((p['spawn_time_s'] - w.time) / w.dt))
            if w is None:
                w = l.World.from_catalog_part(text, xyz=p['spawn_xyz_m'], wxyz=p['spawn_wxyz'])
            else:
                w.add_catalog_part(text, p['spawn_xyz_m'], p['spawn_wxyz'])
                # Spawn validity: the recorded plan came from another engine's
                # run; if this engine's pile now occupies the spawn pose, the
                # replay is no longer a pile this engine built (s10_0005: parts
                # spawned 10-12 mm inside 2408p02). Fail fast, with the reason.
                new = len(w.poses())
                hits = [(pa, pb, g) for pa, pb, g in w.current_contacts() if new in (pa, pb) and -g > 1e-4]
                if hits:
                    pa, pb, g = min(hits, key=lambda x: x[2])
                    invalid = dict(spawn_time_s=p['spawn_time_s'], part_id=p['part_id'], body=new,
                                   other=(pa if pb == new else pb), overlap_mm=-g * 1e3)
                    break
        if invalid:
            record('pile_' + root.parent.name + '/' + root.name, False, report_only=REPLAY_REPORT_ONLY, spawn_invalidated=invalid,
                   parts=len(plan), wall_s=round(time.time() - t0, 1))
            continue
        total = pile['simulated_s']
        w.step(max(0, round((total - 1.0 - w.time) / w.dt)))
        ok, path, deep = settled_world(w, 1.0)
        record('pile_' + root.parent.name + '/' + root.name, ok and deep <= CLEAN_OVERLAP_M, report_only=REPLAY_REPORT_ONLY, parts=len(plan),
               simulated_s=total, worst_path_m=path, deepest_m=deep, wall_s=round(time.time() - t0, 1))

    # 9-10. Robot-only 8+8 bit guard and N6 52-fixture guard (native test binary).
    if a.test_binary:
        assert a.test_binary.is_file()
        tb_sha = sha(a.test_binary)
        e = dict(os.environ, ARM_APPEND_FIXTURE=str(ARM / 'fixture'), ARM_APPEND_OUTPUT=str(a.out / 'robot-only.jsonl'))
        r = subprocess.run([a.test_binary, '--exact', 'pile::python::arm_catalog_append::arm_catalog_robot_only_bit_guard',
                            '--ignored', '--nocapture', '--test-threads=1'], env=e, capture_output=True, text=True, timeout=600)
        # Golden keyed by engine version and servo mode (0.6.12: implicit MuJoCo
        # position-actuator servo is the default). The 0.6.11 golden stays as
        # evidence and still gates explicit-servo runs bit-exactly.
        explicit = os.environ.get('LEGOPHYS_SERVO_EXPLICIT') == '1' or os.environ.get('LEGOPHYS_SERVO_IMPLICIT') == '0'
        vt = tuple(int(x) for x in a.version.split('.')[:3])
        golden = ARM / ('before/robot-only.jsonl' if vt < (0, 6, 12) or explicit
                        else 'before-0.6.12-servo-implicit/robot-only.jsonl')
        same = r.returncode == 0 and (a.out / 'robot-only.jsonl').read_bytes() == golden.read_bytes()
        record('arm_robot_only_8plus8', same, test_binary_sha=tb_sha, rc=r.returncode, golden=str(golden.relative_to(ARM)))
        lst = subprocess.run([a.test_binary, '--list', '--ignored'], capture_output=True, text=True).stdout
        name = next(x.rsplit(': ', 1)[0] for x in lst.splitlines() if 'reference_hinge_n6_packet' in x)
        e = dict(os.environ, HINGE_N6_OUTPUT=str(a.out / 'n6.json'),
                 HINGE_ROBOT_XML=str(DATA / 'lego-canonical/piles/assets/robot-model/so101.xml'),
                 HINGE_N6_STATES=str(OUT / 'physics-reference-suite-v1/baseline-001/rust-states.jsonl'))
        r = subprocess.run([a.test_binary, '--exact', name, '--ignored', '--nocapture', '--test-threads=1'], env=e,
                           capture_output=True, text=True, timeout=600)
        record('n6_52_fixture', r.returncode == 0 and sha(a.out / 'n6.json') == N6_SHA, rc=r.returncode)
    else:
        record('arm_robot_only_8plus8', False, not_run=True)
        record('n6_52_fixture', False, not_run=True)

    gates = [r for r in results if not r.get('report_only')]
    summary = dict(version=a.version, native_sha256=a.native_sha, passed=all(r['passed'] for r in gates),
                   failed=[r['check'] for r in gates if not r['passed']], checks=len(gates),
                   report_only=[dict(check=r['check'], passed=r['passed'], reason=r['report_only']) for r in results if r.get('report_only')])
    (a.out / 'SUMMARY.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
