"""legophys 0.6.5 acceptance suite (frozen gates; one run per check; stop on unexpected error).

Usage:
  python accept_065.py --pkg DIR --native-sha SHA --version V --out OUTDIR [--test-binary BIN]

--pkg: directory containing the unpacked `legophys` package (wheel contents).
--test-binary: checkout-specific cfg(test) native binary, built with
  `cargo test --locked --offline --release --features python --lib --no-run`
  and RUSTFLAGS='-C link-arg=/usr/lib/aarch64-linux-gnu/libpython3.12.so'.
  It enables the arm 8+8-tick and N6 52-fixture bit guards; if it is omitted,
  those two checks are reported NOT RUN, and the suite cannot pass.

Gates are unchanged from their sources. Minimal repros are hard gates. Piles:
a live statistical test of 20 fixed-seed piles from the data worker's generator,
each gated on finite and deepest overlap <= 1 mm; the check passes if >= 80% are
accepted, and it reports the overlap distribution and ms/tick against part count.
Each check writes a record line to OUTDIR/results.jsonl.
"""
import argparse, hashlib, json, math, os, subprocess, sys, time, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path('/mnt/dockyard/lego-robot-data')
OUT = DATA / 'outputs'
B = OUT / 'physics-pile-defects-b'
ARM = OUT / 'physics-reference-suite-v1/arm-catalog-append-001'
N6_SHA = '5c1699d990ec91bcceca139b1d587e1b7a3ab6f685d022b287cb9a1a4f6b756f'
PILE_SEEDS = list(range(1, 21))  # fixed live-generator seeds
PILE_WORKERS = 8
LIST_SHA = '63cefb13e9a95f87b71aa20f6a670ff61afddc09ca7cfe0027789333d1382f8d'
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

    def record(name, ok, **m):
        rec = dict(check=name, passed=bool(ok), **m)
        results.append(rec); log.write(json.dumps(rec) + '\n'); log.flush()
        print(('PASS ' if ok else 'FAIL ') + name, json.dumps(m)[:300], flush=True)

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

    # 8. Live statistical pile test (coordinator: replaces chaotic replays).
    # 20 fixed seeds with the data worker's generator on the candidate wheel;
    # per-pile gate finite and deepest overlap <= 1 mm; suite needs >= 80%.
    gen = OUT / 'pile-generator-001/build_large_catalog_piles.py'
    lst = OUT / 'rust-catalog-v2/pile-eligible-277/list-v12.json'
    assert sha(lst) == LIST_SHA
    from concurrent.futures import ThreadPoolExecutor
    def one(seed):
        d = a.out / f'piles/seed{seed:02d}'
        d.mkdir(parents=True)
        r = subprocess.run([sys.executable, gen, '--eligible', lst, '--output', d, '--piles', '1', '--max-attempts', '1',
                            '--seed', str(seed), '--settle-s', '20', '--engine-override', '--status', f'accept_065 {a.version}'],
                           env=env, capture_output=True, text=True, timeout=7200)
        (d / 'generator.log').write_text(r.stdout + r.stderr)
        rows = [json.loads(x) for x in (d / 'attempts.jsonl').read_text().splitlines()] if (d / 'attempts.jsonl').exists() else []
        return seed, r.returncode, rows[-1] if rows else {}
    with ThreadPoolExecutor(PILE_WORKERS) as ex:
        piles = list(ex.map(one, PILE_SEEDS))
    accepted, clean, overlaps, timing = 0, 0, [], []
    for seed, rc, row in piles:
        # Full unchanged generator acceptance: finite, settled (1 s / 1e-4 m),
        # no part below table, on table region, deepest overlap <= 1 mm.
        ok = rc == 0 and 'error' not in row and row.get('passed') is True
        accepted += ok
        clean += bool(ok and row.get('clean_overlap_le_0p1mm'))
        overlaps.append(row.get('deepest_overlap_mm'))
        if row.get('simulated_s') and row.get('wall_s'):
            timing.append((row.get('parts'), 1e3 * row['wall_s'] / (row['simulated_s'] / 0.002)))
        log.write(json.dumps(dict(pile_seed=seed, rc=rc, accepted=ok, row=row)) + '\n')
    fraction = accepted / len(PILE_SEEDS)
    ov = sorted(x for x in overlaps if x is not None)
    q = lambda f: ov[min(len(ov) - 1, int(f * len(ov)))] if ov else None
    record('live_piles_20', fraction >= 0.8, accepted=accepted, n=len(PILE_SEEDS), fraction=fraction,
           clean_0p1mm_fraction=clean / len(PILE_SEEDS),
           overlap_mm_quantiles=dict(min=q(0), median=q(.5), p90=q(.9), max=ov[-1] if ov else None),
           ms_per_tick_vs_parts=sorted(timing))

    # 9-10. Robot-only 8+8 bit guard and N6 52-fixture guard (native test binary).
    if a.test_binary:
        assert a.test_binary.is_file()
        tb_sha = sha(a.test_binary)
        e = dict(os.environ, ARM_APPEND_FIXTURE=str(ARM / 'fixture'), ARM_APPEND_OUTPUT=str(a.out / 'robot-only.jsonl'))
        r = subprocess.run([a.test_binary, '--exact', 'pile::python::arm_catalog_append::arm_catalog_robot_only_bit_guard',
                            '--ignored', '--nocapture', '--test-threads=1'], env=e, capture_output=True, text=True, timeout=600)
        same = r.returncode == 0 and (a.out / 'robot-only.jsonl').read_bytes() == (ARM / 'before/robot-only.jsonl').read_bytes()
        record('arm_robot_only_8plus8', same, test_binary_sha=tb_sha, rc=r.returncode)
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

    summary = dict(version=a.version, native_sha256=a.native_sha, passed=all(r['passed'] for r in results),
                   failed=[r['check'] for r in results if not r['passed']], checks=len(results))
    (a.out / 'SUMMARY.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
