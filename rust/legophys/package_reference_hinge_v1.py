#!/usr/bin/env python3
"""Exclusive read-only artifact handoff; imports/runs NO dynamics engine."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
ROOT=Path(__file__).resolve().parents[2]
OUT=Path('/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1')
DEST=OUT/'hinge-001-checkpoint-001'
BASE='268fcb35cd54666cf0dc3ab38919a7afa591e835'
FREEZE='b37a8a216cc75b7e7726207a10c1fa1909b88a4b'
BIN=ROOT/'rust/legophys/target-reference-hinge-v1/release/deps/legophys-310d4d1fdeeb943c'
SHA='05e661bf18fec2455e83c1af4f3e2c3333dde229c655cd95284e1b68d98c990a'
LOGROOT=Path('/home/claude/.dockyard-oxide/87606d7c-fe9e-49a4-9a90-489211897605/outputs')
LOGS=['command-af633e79-1636-4b30-a350-cb0b894df98a','command-59ec85a1-0a35-473d-a313-bb810ca54c46',
      'command-f6da9b49-23bd-4469-a15a-f11d168dda3e','command-7e0f3a3c-209a-405f-b1c8-ad7f0938cd68',
      'command-e421a883-7ec2-4700-bc24-8bed94349fe8','command-d6c3e457-ec55-465b-8a5d-21cf0d958f1a',
      'command-fcb39ac8-a1e8-439b-bbb0-47b1562ae853','command-24e2dd60-ef3b-4493-bcd6-364b897d1006',
      'command-64316d53-b70b-49ac-b041-6cb5acda1ff0','command-1a05b696-f62c-40f4-94d0-fc6943dba25f']
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*args])
def save(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def main():
    assert not git('status','--porcelain').strip(),'commit reports before packaging'
    assert sha(BIN)==SHA
    tip=git('rev-parse','HEAD').decode().strip()
    guards={}
    for name in git('diff-tree','--no-commit-id','--name-only','-r',FREEZE).decode().splitlines():
        assert (ROOT/name).read_bytes()==git('show',f'{FREEZE}:{name}'),f'implementation freeze changed: {name}'
        guards[name]=sha(ROOT/name)
    before=OUT/'hinge-001-build/n6-before.json';after=OUT/'hinge-001-build/n6-after.json'
    assert before.read_bytes()==after.read_bytes()
    result=json.loads((OUT/'hinge-001-run/COMPLETE.json').read_text())
    assert result['status']=='complete' and result['rust_steps']==result['mujoco_steps']==200 and result['other_case_steps']==0
    assert not (OUT/'hinge-001-run/STOPPED.json').exists()
    DEST.mkdir(exist_ok=False)
    for src,dst in [('hinge-001-build','build-before-after'),('hinge-001-run','case4-run'),('hinge-001-setup','reference-setup')]:
        shutil.copytree(OUT/src,DEST/dst)
    shutil.copyfile(OUT/'hinge-001-readonly-audit.json',DEST/'readonly-audit.json')
    shutil.copyfile(OUT/'SCOPE.md',DEST/'ORIGINAL_SCOPE.md')
    shutil.copyfile(BIN,DEST/'native-after');(DEST/'native-after').chmod(0o555)
    for name in ['REFERENCE_HINGE_V1_PLAN.md','REFERENCE_HINGE_V1_PINS.md','REFERENCE_HINGE_V1_OUTCOME.md',
                 'REFERENCE_SUITE_V1_SPEC.json','REFERENCE_SUITE_V1_FREEZE.md','REFERENCE_SUITE_V1_OUTCOME.md',
                 'REFERENCE_SUITE_V1_PINS.md','reference_suite_v1.py','reference_hinge_v1.py',
                 'audit_reference_hinge_v1.py','package_reference_hinge_v1.py','Cargo.toml','Cargo.lock']:
        shutil.copyfile(ROOT/'rust/legophys'/name,DEST/name)
    (DEST/'logs').mkdir()
    for job in LOGS:shutil.copyfile(LOGROOT/f'{job}.txt',DEST/'logs'/f'{job}.txt')
    subprocess.run(['git','-C',str(ROOT),'bundle','create',str(DEST/'source.bundle'),f'{BASE}..HEAD'],check=True)
    subprocess.run(['git','-C',str(ROOT),'archive','--format=tar.gz',f'--output={DEST}/source-after.tar.gz',tip,'rust/legophys','docs/legophys.md'],check=True)
    sources=git('ls-tree','-r','--name-only',tip,'rust/legophys','docs/legophys.md').decode().splitlines()
    save(DEST/'provenance.json',dict(base=BASE,plan='8f645e3e18375a30a1e780c3642332073ff06a18',
        implementation_freeze=FREEZE,report_tip=tip,worktree=str(ROOT),
        native_after_sha256=SHA,native_before_sha256=sha(DEST/'build-before-after/native-before'),
        frozen_implementation_guards=guards,source_pins={s:sha(ROOT/s) for s in sources},
        original_checkpoint_manifest_sha256='2afa7d72d88c2c12b96b7a8c2c79f9a8e013e5ff24a099dd1db623ea44cf1f1d',
        original_checkpoint_unchanged=True,n6_exact_f64_fields=5616,n6_fixtures=52,
        n6_before_after_packet_sha256=sha(before),rust_case4_steps=200,mujoco_case4_steps=200,other_case_steps=0,
        new_engine_steps_packaging=0,warning='Original grasp-slip RED preserved. Engine NOT fully qualified. One controlled API slot only; no production adoption/dry friction/contact/limit coverage.'))
    files={str(p.relative_to(DEST)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(DEST.rglob('*')) if p.is_file()}
    save(DEST/'manifest.json',dict(schema='legophys-reference-hinge-checkpoint-v1',files=files))
    for name,pin in files.items():assert sha(DEST/name)==pin['sha256'] and (DEST/name).stat().st_size==pin['bytes']
    assert sha(BIN)==SHA
    print(json.dumps(dict(path=str(DEST),payload_files=len(files),source_files=len(sources),tip=tip,
        manifest_sha256=sha(DEST/'manifest.json'),bundle_sha256=sha(DEST/'source.bundle'),new_engine_steps=0),indent=2))
if __name__=='__main__':main()
