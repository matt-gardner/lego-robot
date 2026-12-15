#!/usr/bin/env python3
"""Standard-library-only immutable hinge/N6 ledger audit. NO engine imports/steps."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=Path('/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def finite(v):
    if isinstance(v,dict):return all(finite(x) for x in v.values())
    if isinstance(v,list):return all(finite(x) for x in v)
    return not isinstance(v,float) or math.isfinite(v)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    run=OUT/'hinge-001-run';build=OUT/'hinge-001-build'
    old=OUT/'baseline-001-checkpoint-001'
    start,result=read(run/'STARTED.json'),read(run/'COMPLETE.json')
    assert result['status']=='complete' and not (run/'STOPPED.json').exists()
    assert sha(start['binary'])==start['binary_sha256']=='05e661bf18fec2455e83c1af4f3e2c3333dde229c655cd95284e1b68d98c990a'
    assert sha(ROOT/'rust/legophys/REFERENCE_SUITE_V1_SPEC.json')==start['spec_sha256']=='430806d18fe3afbae4ebb425b798b44ecb35d7b509dc215b8f5db2beaa22b6f7'
    assert sha(build/'native-before')=='26b6caa0f0fa9d6c2f3cd75b7546d5ddd60e9b0d09ec81f64c86dae627aaa15f'
    before,after=(build/'n6-before.json').read_bytes(),(build/'n6-after.json').read_bytes()
    assert before==after and sha(build/'n6-after.json')==start['n6_packet_sha256']
    n6=json.loads(before);assert n6['engine_steps']==0 and len(n6['fixtures'])==52
    fields=sum(len(v) for f in n6['fixtures'] for v in f.values())
    assert fields==5616 and all(len(v)==16 for f in n6['fixtures'] for values in f.values() for v in values)
    newref=[json.loads(line) for line in (run/'mujoco-case4.jsonl').read_text().splitlines()]
    rust=[json.loads(line) for line in (run/'rust-case4.jsonl').read_text().splitlines()]
    assert finite(newref) and finite(rust) and finite(result)
    assert [r['step'] for r in rust]==[r['step'] for r in newref]==list(range(201))
    assert all(r['case']==4 for r in rust+newref)
    assert all(r['contacts']==0 for r in newref)
    assert start['rust_steps']==result['rust_steps']==200 and start['mujoco_steps']==result['mujoco_steps']==200
    assert start['other_case_steps']==result['other_case_steps']==start['warmup_steps']==0
    errors=dict(angle_rad=max(abs(r['q'][0]-m['q'][0]) for r,m in zip(rust,newref)),
        angular_velocity_rad_s=max(abs(r['dq'][0]-m['dq'][0]) for r,m in zip(rust,newref)))
    assert errors==result['parity_errors']
    assert result['parity_bounds']==start['parity_bounds']==dict(angle_rad=0.00005,angular_velocity_rad_s=0.0005)
    assert result['rust_parity']=='pass' and all(v<=result['parity_bounds'][k] for k,v in errors.items())
    original=read(old/'baseline/outcome-case4.json')
    for key in ['adequacy_errors','adequacy_bounds','independent_checks','reference_adequacy']:
        assert original[key]==result[key]
    assert result['reference_adequacy']=='adequate' and not result['independent_checks']['warnings']
    # Byte-identity is reference-setup reproducibility, NOT cross-engine trajectory grading.
    assert (run/'mujoco-case4.jsonl').read_bytes()==(old/'baseline/mujoco-case4.jsonl').read_bytes()
    assert (OUT/'hinge-001-setup/case4.xml').read_bytes()==(old/'setup-frozen/case4.xml').read_bytes()
    # Rehash EVERY old checkpoint payload to demonstrate nothing was changed.
    assert sha(old/'manifest.json')=='2afa7d72d88c2c12b96b7a8c2c79f9a8e013e5ff24a099dd1db623ea44cf1f1d'
    old_files=read(old/'manifest.json')['files']
    for name,pin in old_files.items():assert sha(old/name)==pin['sha256'] and (old/name).stat().st_size==pin['bytes']
    receipt=dict(status='PASS_READ_ONLY',engine_imports=0,new_engine_steps=0,rust_case4_steps=200,mujoco_case4_steps=200,
        other_case_steps=0,n6_fixtures=52,n6_exact_f64_fields=fields,n6_exact_bits=fields*64,
        n6_before_after_sha256=sha(build/'n6-after.json'),native_before_sha256=sha(build/'native-before'),
        native_after_sha256=sha(start['binary']),reference_raw_matches_original=True,
        original_checkpoint_payloads_rehashed=len(old_files),original_checkpoint_unchanged=True,
        parity_errors=errors,reference_adequacy=result['reference_adequacy'],rust_parity=result['rust_parity'],
        raw_rust_sha256=sha(run/'rust-case4.jsonl'),raw_mujoco_sha256=sha(run/'mujoco-case4.jsonl'),
        complete_sha256=sha(run/'COMPLETE.json'),warning='Controlled slot only; original grasp-slip RED preserved, engine NOT fully qualified.')
    with a.out.open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
