#!/usr/bin/env python3
"""Package the completed ONE baseline without importing/running either engine.
Exclusive destination; never changes the raw baseline or an earlier checkpoint.
"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = Path('/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1')
DEST = OUT/'baseline-001-checkpoint-001'
BASE = '92d4c19733944b5d0629a5a4eb1c503aab3233be'
FREEZE = 'd20daad3d531eb94435ad1f2adf036817b7a3cb2'
NATIVE = ROOT/'rust/legophys/target-reference-suite-v1/release/deps/legophys-310d4d1fdeeb943c'
NATIVE_SHA = 'fa33155c5c1e20eb56d2d424fb7f1fd3120f7c43a4adadbf055e6c3971c75ace'
LOGROOT = Path('/home/claude/.dockyard-oxide/87606d7c-fe9e-49a4-9a90-489211897605/outputs')
LOGS = {
    'initial-build-cfg-error': 'command-87f6f2b5-1d28-4ca4-98d5-ca140f821a7b',
    'build-after-cfg-fix': 'command-5a065bd3-e955-4337-88d9-b4eedded45ca',
    'initial-pure-and-zero-step-export': 'command-3315afe7-c2b9-4ec1-bfb9-b91329ed0f84',
    'final-build-pure-setup': 'command-4b90b10d-d255-45e7-a91d-09fffff1f3a5',
    'final-native-sha-pure-setup002-diff': 'command-0dccfb26-0739-4688-9d8a-e96d6b8dd07b',
    'non-test-check-pure-spec-pins': 'command-aed27b8f-298f-4a32-9dec-9c575cbbcf53',
    'freeze-commit-prebaseline-hashes': 'command-8e71e980-19c7-444a-824e-47202f71a58d',
    'ONE-PAIRED-BASELINE': 'command-0c1331f6-45ae-47c6-b1f0-406d61d7d3ab',
    'post-baseline-readonly-pins-ledger': 'command-5b14f341-6e1f-4031-8226-9c2dcae73fc1',
    'readonly-audit': 'command-13dc3215-1479-4f26-ab98-bad751195884',
    'compiler-and-source-inspection': 'command-2ba5a7ae-9196-4928-b39b-6113916644ff',
}


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args])


def save(p, v):
    with p.open('x') as f:
        json.dump(v, f, indent=2, allow_nan=False); f.write('\n')


def main():
    assert not git('status', '--porcelain').strip(), 'commit scoped reports before packaging'
    assert sha(NATIVE) == NATIVE_SHA
    tip = git('rev-parse', 'HEAD').decode().strip()
    subprocess.run(['git', '-C', str(ROOT), 'merge-base', '--is-ancestor', FREEZE, tip], check=True)
    changed = git('diff-tree', '--no-commit-id', '--name-only', '-r', FREEZE).decode().splitlines()
    frozen_guards = {}
    for name in changed:
        assert (ROOT/name).read_bytes() == git('show', f'{FREEZE}:{name}'), f'frozen source changed: {name}'
        frozen_guards[name] = sha(ROOT/name)
    complete = json.loads((OUT/'baseline-001/COMPLETE.json').read_text())
    assert complete['status'] == 'complete' and complete['first_adequate_reference_failure'] is None
    assert not (OUT/'baseline-001/STOPPED.json').exists()
    DEST.mkdir(exist_ok=False)
    shutil.copytree(OUT/'baseline-001', DEST/'baseline')
    shutil.copytree(OUT/'setup-002', DEST/'setup-frozen')
    shutil.copyfile(OUT/'build-001/robot-fixture.json', DEST/'zero-step-robot-fixture.json')
    shutil.copyfile(OUT/'baseline-001-readonly-audit.json', DEST/'readonly-audit.json')
    shutil.copyfile(OUT/'SCOPE.md', DEST/'SCOPE.md')
    shutil.copyfile(NATIVE, DEST/'legophys-frozen-native')
    (DEST/'legophys-frozen-native').chmod(0o555)
    for name in ['REFERENCE_SUITE_V1_SPEC.json', 'REFERENCE_SUITE_V1_FREEZE.md', 'REFERENCE_SUITE_V1_PINS.md', 'REFERENCE_SUITE_V1_OUTCOME.md', 'reference_suite_v1.py', 'audit_reference_suite_v1.py', 'package_reference_suite_v1.py', 'Cargo.toml', 'Cargo.lock']:
        shutil.copyfile(ROOT/'rust/legophys'/name, DEST/name)
    (DEST/'logs').mkdir()
    for label, job in LOGS.items():
        shutil.copyfile(LOGROOT/f'{job}.txt', DEST/'logs'/f'{label}--{job}.txt')
    subprocess.run(['git', '-C', str(ROOT), 'bundle', 'create', str(DEST/'source.bundle'), f'{BASE}..HEAD'], check=True)
    subprocess.run(['git', '-C', str(ROOT), 'archive', '--format=tar.gz', f'--output={DEST}/source-snapshot.tar.gz', tip, 'rust/legophys', 'docs/legophys.md'], check=True)
    sources = git('ls-tree', '-r', '--name-only', tip, 'rust/legophys', 'docs/legophys.md').decode().splitlines()
    source_pins = {name: sha(ROOT/name) for name in sources}
    save(DEST/'provenance.json', dict(base_commit=BASE, freeze_commit=FREEZE, report_tip=tip,
        branch=git('branch', '--show-current').decode().strip(), worktree=str(ROOT),
        native_sha256=NATIVE_SHA, frozen_source_guards=frozen_guards, source_pins=source_pins,
        new_engine_steps_during_packaging=0, baseline_job=LOGS['ONE-PAIRED-BASELINE'], rust_steps=370, mujoco_steps=570,
        warning='Engine NOT fully qualified. Original grasp-slip RED preserved. Four controlled passes; single-hinge GAP and unsuitable sliding reference NOT ASSESSABLE. No adequate-reference parity failure. No World snapshots, adoption or production fallback.'))
    files = {str(p.relative_to(DEST)): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(DEST.rglob('*')) if p.is_file()}
    save(DEST/'manifest.json', dict(schema='legophys-external-reference-checkpoint-v1', files=files))
    # Verify all copied bytes and source pins, without loading/running native/MJ.
    for name, info in files.items():
        assert (DEST/name).stat().st_size == info['bytes'] and sha(DEST/name) == info['sha256']
    for name, digest in source_pins.items():
        assert sha(ROOT/name) == digest
    assert sha(NATIVE) == NATIVE_SHA
    print(json.dumps(dict(path=str(DEST), manifest_sha256=sha(DEST/'manifest.json'),
        files=len(files), source_files=len(source_pins), bundle_sha256=sha(DEST/'source.bundle'),
        tip=tip, new_engine_steps=0), indent=2))


if __name__ == '__main__':
    main()
