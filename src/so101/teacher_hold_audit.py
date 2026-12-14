"""Offline same-prehold command comparison; never replaces a recorded teacher tape.

Reproduce the recorded final hold, compare a constant-previous-command diagnostic,
and retain native-tick poses/joints plus translation/radius-scaled rotation paths.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from so101.rust_demonstrations import capture_state, canonical, digest, runtime_identity, write_new


def pose_increment(previous, current):
    a,b=np.asarray(previous),np.asarray(current)
    translation=float(np.linalg.norm(b[:3]-a[:3]))
    chord=min(np.linalg.norm(b[3:]-a[3:]),np.linalg.norm(b[3:]+a[3:]))
    return translation,float(4*np.arcsin(np.clip(chord*.5,0.,1.)))


def compare_case(root: Path, output: Path) -> dict:
    from legophys import World
    scene=json.loads((root/'scene.json').read_text());identity=runtime_identity()
    if identity['native_sha256']!=scene['physics']['native_sha256'] or identity['package_version']!='0.4.0':
        raise ValueError('hold diagnosis requires the original exact 0.4 build')
    events=[json.loads(line) for line in (root/'teacher-events.jsonl').read_text().splitlines()]
    completed=[e for e in events if e['status']=='completed'];hold,before=completed[-1],completed[-2]
    if hold['skill']!='hold':raise ValueError('expected an actual recorded final hold')
    rows=[json.loads(line) for line in (root/hold['frames']).read_text().splitlines()]
    previous=json.loads((root/before['frames']).read_text().splitlines()[-1])
    constant=np.asarray(previous['action']['joint_targets_rad'])
    q=json.loads((root/'qualification-teacher.json').read_text());original=q['whole_scene_final_motion_observer']
    snapshot=root/before['snapshot']
    if digest(snapshot)!=before['snapshot_sha256']:raise ValueError('prehold snapshot hash mismatch')
    reports={}
    for variant in ('recorded_ramp','constant_previous_command_counterfactual'):
        world=World.restore(snapshot.read_bytes());world.configure_settlement(1.,.0001)
        start_tick=original['start_tick'];last_pose=None;trans=rot=0.;trace=[]
        radius=next(body['radius_m'] for body in original['bodies'] if body['kind']=='arm_link' and body['name']=='gripper')
        def sample(command):
            nonlocal last_pose,trans,rot
            if world.tick<start_tick:return
            pose=world.arm_poses()[4]
            step_t=step_r=0.
            if last_pose is not None:
                step_t,step_r=pose_increment(last_pose,pose);trans+=step_t;rot+=step_r
            last_pose=pose
            trace.append({'tick':world.tick,'time_s':world.time,'window_time_s':(world.tick-start_tick)*world.dt,
                'command_joint_targets_rad':list(command),'actual_joint_positions_rad':world.joints(),
                'joint_velocities_rad_s':world.joint_velocities(),'gripper_pose_xyz_wxyz':pose,
                'translation_step_m':step_t,'rotation_step_rad':step_r,'radius_scaled_rotation_step_m':radius*step_r,
                'translation_path_m':trans,'rotation_path_rad':rot,'radius_scaled_rotation_path_m':radius*rot,
                'combined_surface_path_m':trans+radius*rot})
        for row in rows:
            if variant=='recorded_ramp' and capture_state(world)!=row['pre']:raise ValueError('recorded pre-state mismatch')
            command=row['action']['joint_targets_rad'] if variant=='recorded_ramp' else constant.tolist()
            world.control(command)
            for _ in range(row['action']['ticks']):world.step(1);sample(command)
            if variant=='recorded_ramp' and capture_state(world)!=row['post']:raise ValueError('recorded post-state mismatch')
        observer=world.settlement();worst=max(observer['bodies'],key=lambda item:item['path_bound_m'])
        trace_path=output/f'{root.name}-{variant}-final1s.jsonl'
        with trace_path.open('x') as stream:
            for point in trace:stream.write(canonical(point)+'\n')
        trace_path.chmod(0o644)
        gripper=next(body for body in observer['bodies'] if body['kind']=='arm_link' and body['name']=='gripper')
        if abs(gripper['path_bound_m']-(trans+radius*rot))>1e-10:raise ValueError('independent/native path decomposition mismatch')
        if variant=='recorded_ramp' and abs(observer['worst_path_m']-original['worst_path_m'])>1e-10:
            raise ValueError('recorded observer report did not reproduce')
        reports[variant]={'observer':observer,'worst_body':worst,'gripper_translation_path_m':trans,
            'gripper_radius_scaled_rotation_path_m':radius*rot,'gripper_combined_path_m':trans+radius*rot,
            'trace':{'path':trace_path.name,'sha256':digest(trace_path),'samples':len(trace)},
            'command_range_rad':np.ptp(np.array([point['command_joint_targets_rad'] for point in trace]),axis=0).tolist()}
    targets=np.array([row['action']['joint_targets_rad'] for row in rows])
    return {'attempt':root.name,'scene_sha256':scene['scene_xml_sha256'],'native_sha256':identity['native_sha256'],
        'original_qualification_sha256':digest(root/'qualification-teacher.json'),
        'prehold_snapshot':{'path':str(snapshot),'sha256':digest(snapshot)},
        'recorded_full_hold_command_range_rad':np.ptp(targets,axis=0).tolist(),
        'previous_command_rad':constant.tolist(),'variants':reports,'original_grades_changed':False,
        'counterfactual_is_teacher_data':False,'scope':'OFFLINE diagnosis only, no live attempt moved or relabelled'}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv);args.output.mkdir(parents=True,exist_ok=False)
    if len(args.attempt)>2:parser.error('diagnosis bounded to two recorded holds')
    result={'schema':'teacher-hold-command-comparison-v1','producer_sha256':digest(Path(__file__)),
        'scope':'Offline same-prehold comparison; NO new teacher collection, no old-grade/tape changes',
        'cases':[compare_case(root,args.output) for root in args.attempt]}
    write_new(args.output/'comparison.json',result)
    for case in result['cases']:
        print(case['attempt'])
        for name,value in case['variants'].items():
            print(name,'settled',value['observer']['settled'],'path_mm',value['observer']['worst_path_m']*1000,
                  'translation_mm',value['gripper_translation_path_m']*1000,
                  'radius_rotation_mm',value['gripper_radius_scaled_rotation_path_m']*1000)


if __name__=='__main__':main()
