#!/usr/bin/env python3
"""ONE pinned single-box F1 run, unchanged physics/settings/gates.
prepare: fresh construct at ZERO native ticks. run: EXACT3000ticks, passive ledger.
No MuJoCo, snapshots, sweeps, automaticretry, hidden settling or force certificate.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import traceback

REPRO=Path('/mnt/dockyard/lego-robot-data/outputs/pile-jitter-repro-002/repro.json')
REPRO_SHA='36992bcd46d24a0d87d8df2fa070fab7d5ec6f18836dbebc75ed770a26b52f29'
MANIFEST_SHA='a1aef4381842e56d279260e8d597960fb20d63cf738d1939da5efa9383a3e621'
STEPS=3000
TRACE_CAP=64*1024*1024

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def norm(v):return math.sqrt(sum(x*x for x in v))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','run']);p.add_argument('--native',type=Path,required=True);p.add_argument('--sha256',required=True);p.add_argument('--version',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert sha(a.native)==a.sha256 # BEFORE actual extension import/execution
    assert sha(REPRO)==REPRO_SHA
    repro=json.loads(REPRO.read_bytes());row=next(r for r in repro['rows'] if r['part_id']=='11036')
    path=Path(row['manifest']);raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==row['manifest_sha256']==MANIFEST_SHA
    manifest=json.loads(raw);assert len(manifest['shapes'])==1 and manifest['shapes'][0]['kind']=='box'
    import legophys,legophys._native as native
    assert Path(native.__file__).resolve()==a.native.resolve() and legophys.__version__==a.version
    assert 'mujoco' not in sys.modules,'No MuJoCo backend/renderer is involved'
    a.out.mkdir(parents=True,exist_ok=False)
    pins=dict(native=str(a.native),native_sha256=a.sha256,version=a.version,repro=str(REPRO),repro_sha256=REPRO_SHA,
        manifest=str(path),manifest_sha256=MANIFEST_SHA,xyz=row['xyz'],wxyz=row['wxyz'],declared_steps=STEPS,dt_s=.002,
        gate=dict(window_s=1.,max_motion_m=1e-4,criterion='path'),last_window_rate_bounds=dict(linear_m_s=1e-4,angular_rad_s=.003),terminal_cold_overlap_bound_m=1e-5,
        trace_cap_bytes=TRACE_CAP,ledger_scope='existing observational model-only, NOT hardware-force certification',snapshots_loaded=0,mujoco_steps=0)
    save(a.out/('STARTED.json' if a.mode=='run' else 'SETUP_STARTED.json'),pins)
    w=None
    try:
        w=legophys.World.from_catalog_part(raw.decode(),xyz=row['xyz'],wxyz=row['wxyz'])
        assert w.dt==.002 and w.tick==0 and len(w.poses())==1
        props=w.body_mass_properties()[0]
        if a.mode=='prepare':
            save(a.out/'SETUP.json',dict(status='PASS_ZERO_STEP_SETUP',properties=props,initial_pose=w.poses()[0],initial_velocity=w.velocities()[0],native_steps=0,mujoco_steps=0))
            print('SETUP PASS: pinned one-box input/actual runtime; ZERO steps');return
        w.configure_settlement(1.,max_motion_m=1e-4)
        w.configure_impulse_ledger(True)
        samples=[];size=0;worst_linear=0.;worst_angular=0.;last_ledger=None
        with (a.out/'trace.jsonl').open('xb') as f:
            def emit(value):
                nonlocal size
                line=(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n').encode()
                if size+len(line)>TRACE_CAP:raise RuntimeError('64MiB trace cap: STOP/preserve/no retry')
                f.write(line);f.flush();size+=len(line)
            emit(dict(event='initial',tick=0,time_s=w.time,pose=w.poses()[0],velocity=w.velocities()[0],properties=props))
            for k in range(1,STEPS+1):
                depth=w.step(1)
                pose=w.poses()[0];velocity=w.velocities()[0]
                assert all(math.isfinite(x) for x in pose+velocity)
                observed=w.impulse_ledger(body_id=1);ledger=observed['last_native_interval']
                assert ledger is not None and ledger['dropped_records']==0 and ledger['pre_tick']==k-1 and ledger['post_tick']==k
                record=dict(tick=w.tick,time_s=w.time,pose=pose,velocity=velocity,step_depth_m=depth,
                    cached_preintegration_contacts=w.cached_pile_contact_geometry(),contact_producers=w.solver_contact_methods(),ledger=ledger)
                emit(record);last_ledger=ledger
                if k>=2500:
                    linear=norm(velocity[:3]);angular=norm(velocity[3:]);worst_linear=max(worst_linear,linear);worst_angular=max(worst_angular,angular)
                    samples.append((pose[2],linear,angular))
            assert w.tick==STEPS
        settlement=w.settlement(criterion='path');cold=w.current_contacts_with_methods()
        overlap=max([-r[2] for r in cold],default=0.)
        result=dict(status='complete',native_steps=w.tick,mujoco_steps=0,dt_s=w.dt,properties=props,settlement=settlement,
            final_pose=w.poses()[0],final_velocity=w.velocities()[0],final_cold_contacts=cold,terminal_overlap_proxy_m=overlap,
            last_1s=dict(samples=len(samples),max_linear_speed_m_s=worst_linear,max_angular_speed_rad_s=worst_angular,z_range_m=max(r[0] for r in samples)-min(r[0] for r in samples)),
            declared_green_checks=dict(path_settled=bool(settlement['settled']),linear_rate=worst_linear<=1e-4,angular_rate=worst_angular<=.003,overlap=overlap<=1e-5),
            target_rocking_red_reproduced=bool(not settlement['settled'] and worst_angular>.003),
            trace_bytes=size,trace_sha256=sha(a.out/'trace.jsonl'),native_sha256=a.sha256,snapshots_loaded=0,
            warning='Rust-only minimal component evidence, not force certification/whole-engine qualification. Original grasp-slip and other pile REDs preserved.')
        save(a.out/'RESULT.json',result)
        print(json.dumps({k:result[k] for k in ['status','native_steps','target_rocking_red_reproduced','last_1s','declared_green_checks','trace_bytes','trace_sha256']},indent=2))
    except BaseException:
        save(a.out/'STOPPED.json',dict(status='stopped_no_retry',native_steps=None if w is None else w.tick,error=traceback.format_exc()));raise
if __name__=='__main__':main()
