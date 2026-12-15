#!/usr/bin/env python3
"""ONE case4-only paired test; original frozen reference/spec/bounds unchanged.
No other case can run. No retry. prepare does zero integration/forward calls.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
import numpy as np
import reference_suite_v1 as frozen

ROOT=Path(__file__).resolve().parents[2]
ORIGINAL=Path('/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1/baseline-001-checkpoint-001')
SPEC=ROOT/'rust/legophys/REFERENCE_SUITE_V1_SPEC.json'
BUILD=Path('/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1/hinge-001-build')
PARITY={'angle_rad':0.00005,'angular_velocity_rad_s':0.0005}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','run'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--binary',type=Path)
    p.add_argument('--binary-sha256')
    args=p.parse_args()
    spec=json.loads(SPEC.read_text());frozen.schema(spec)
    assert frozen.digest(SPEC)=='430806d18fe3afbae4ebb425b798b44ecb35d7b509dc215b8f5db2beaa22b6f7'
    assert (ROOT/'rust/legophys/reference_suite_v1.py').read_bytes()==(ORIGINAL/'reference_suite_v1.py').read_bytes()
    c=spec['cases'][3];assert c['id']==4 and c['steps']==200 and spec['dt_s']==0.002
    xml=frozen.model_xml(spec,c)+'\n'
    assert xml.encode()==(ORIGINAL/'setup-frozen/case4.xml').read_bytes()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.mode=='prepare':
        _,m,d=frozen.setup(spec,c)
        properties=frozen.properties_check(spec,c,m)
        frozen.save(args.out/'setup.json',dict(steps=0,forward_calls=0,nq=m.nq,nv=m.nv,properties=properties,
            versions=frozen.pins(),spec_sha256=frozen.digest(SPEC),parity_bounds=PARITY))
        with (args.out/'case4.xml').open('x') as f:f.write(xml)
        print('PREPARE PASS: unchanged case4 XML/properties and parity bounds; ZERO engine integration')
        return
    assert frozen.digest(args.binary)==args.binary_sha256
    assert (BUILD/'n6-before.json').read_bytes()==(BUILD/'n6-after.json').read_bytes()
    assert frozen.digest(BUILD/'n6-after.json')=='5c1699d990ec91bcceca139b1d587e1b7a3ab6f685d022b287cb9a1a4f6b756f'
    current=frozen.pins()
    assert current['mujoco']=='3.17.0'
    original=json.loads((ORIGINAL/'baseline/STARTED.json').read_text())
    assert current['package_files']==original['versions']['package_files']
    start=dict(status='started',case=4,rust_steps=200,mujoco_steps=200,other_case_steps=0,
        warmup_steps=0,spec_sha256=frozen.digest(SPEC),versions=current,
        binary=str(args.binary),binary_sha256=args.binary_sha256,
        source_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        parity_bounds=PARITY,n6_packet_sha256=frozen.digest(BUILD/'n6-after.json'))
    frozen.save(args.out/'STARTED.json',start)
    begun=time.monotonic()
    try:
        command=[str(args.binary),'--exact','arm::revolute::tests::reference_hinge_frozen_case4','--ignored','--nocapture','--test-threads=1']
        frozen.save(args.out/'native-command.json',command)
        env=dict(os.environ,HINGE_SPEC=str(SPEC),HINGE_OUTPUT=str(args.out/'rust-case4.jsonl'))
        with (args.out/'native-command.log').open('x') as f:
            subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)
        rust=[json.loads(line) for line in (args.out/'rust-case4.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rust]==list(range(201))
        ref,checks=frozen.run_mujoco(spec,c,args.out)
        evaluated=frozen.evaluate(spec,c,[],ref,checks)
        errors={'angle_rad':float(np.max(np.abs(frozen.maximum(rust,'q')-frozen.maximum(ref,'q')))),
                'angular_velocity_rad_s':float(np.max(np.abs(frozen.maximum(rust,'dq')-frozen.maximum(ref,'dq'))))}
        adequate=evaluated['reference_adequacy']=='adequate'
        result=dict(status='complete',case=4,name='Genuine one-coordinate revolute joint in gravity',
            rust_api='legophys::arm::revolute::RevoluteJoint::step (shared actual N1/N6 core)',
            reference_adequacy=evaluated['reference_adequacy'],adequacy_errors=evaluated['adequacy_errors'],
            adequacy_bounds=evaluated['adequacy_bounds'],independent_checks=evaluated['independent_checks'],
            rust_parity='not assessable' if not adequate else 'pass' if frozen.bound(errors,PARITY) else 'fail',
            parity_errors=errors,parity_bounds=PARITY,rust_steps=200,mujoco_steps=200,other_case_steps=0,
            elapsed_s=time.monotonic()-begun,
            warning='Engine NOT fully qualified; original grasp-slip RED preserved. No dry friction/contacts/limits/production adoption implied. Original case4 GAP remains historical; only this new API coverage result supersedes its coverage slot.')
        frozen.save(args.out/'COMPLETE.json',result)
        print(json.dumps(result,indent=2))
    except BaseException:
        frozen.save(args.out/'STOPPED.json',dict(status='stopped_no_retry',error=traceback.format_exc(),elapsed_s=time.monotonic()-begun))
        raise

if __name__=='__main__':main()
