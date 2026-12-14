"""One observation/decision at a time: an actual camera-driven LM teacher.

The caller must inspect the named image, choose a bounded skill and give a short
public decision rationale. No precomputed trajectory, object-pose target, teacher
API, continuous background trainer or physics advancement during thought pauses.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import time
import zlib

import numpy as np

from so101.rust_demonstrations import (capture_state, diagnostics, canonical, digest,
    runtime_identity, write_new, relative_position, relative_quaternion)
from so101.rust_wrist_labels import apply_state, calibration

NATIVE_SHA = 'a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177'


def _png(path, array):
    height, width, _ = array.shape
    def chunk(tag, body):
        return struct.pack('>I', len(body))+tag+body+struct.pack('>I', zlib.crc32(tag+body)&0xffffffff)
    raw = b''.join(b'\x00'+row.tobytes() for row in array)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
                     +chunk(b'IDAT', zlib.compress(raw))+chunk(b'IEND', b''))
    path.chmod(0o644)


def _load(root):
    import mujoco as mj
    from legophys import World
    scene = json.loads((root/'scene.json').read_text())
    identity = runtime_identity()
    if identity['package_version'] != '0.4.0' or identity['native_sha256'] != NATIVE_SHA:
        raise ValueError('camera teacher requires the deliberately pinned 0.4 runtime')
    events = [json.loads(line) for line in (root/'teacher-events.jsonl').read_text().splitlines()] if (root/'teacher-events.jsonl').exists() else []
    if events and events[-1]['status'] != 'completed':
        raise ValueError('previous decision did not safely complete; preserve it and stop')
    snapshot = root/events[-1]['snapshot'] if events else root/'initial.snapshot04'
    expected = events[-1]['snapshot_sha256'] if events else scene['initial_snapshot']['sha256']
    if digest(snapshot) != expected or digest(Path(scene['scene_xml_path'])) != scene['scene_xml_sha256']:
        raise ValueError('teacher scene/snapshot hash mismatch')
    world = World.restore(snapshot.read_bytes())
    model = mj.MjModel.from_xml_path(scene['scene_xml_path']); data = mj.MjData(model)
    apply_state(model, data, capture_state(world), scene['mapping'])
    return scene, events, world, model, data


def observe(root, frame_id, world, model, data, mapping):
    """Raster camera observation only; target segmentation/poses are NOT exposed to teacher."""
    import mujoco as mj
    apply_state(model, data, capture_state(world), mapping)
    model.vis.quality.offsamples = 0
    renderer = mj.Renderer(model, height=480, width=640)
    try:
        renderer.update_scene(data, camera='wrist_cam')
        image = renderer.render(); path = root/f'{frame_id}-wrist.png'; _png(path, image)
        renderer.enable_depth_rendering(); depth = renderer.render()
        depth_path = root/f'{frame_id}-wrist-depth.npy'; np.save(depth_path, depth)
        renderer.disable_depth_rendering()
        cam = mj.MjvCamera(); cam.lookat[:] = [.22, 0, .035]; cam.distance=.37; cam.azimuth=135; cam.elevation=-38
        renderer.update_scene(data, camera=cam)
        overview = root/f'{frame_id}-overview.png'; _png(overview, renderer.render())
    finally:
        renderer.close()
    camera = model.camera('wrist_cam').id
    rotation = data.cam_xmat[camera].reshape(3, 3)
    contract = calibration(model)
    # Review observations are 640x480; actual intended training film remains320x240.
    contract.update(width=640, height=480, intrinsic_matrix=(np.array(contract['intrinsic_matrix'])*[[2,1,2],[1,2,2],[1,1,1]]).tolist(),
        position_m=data.cam_xpos[camera].tolist(), right=rotation[:,0].tolist(), up=rotation[:,1].tolist(), forward=(-rotation[:,2]).tolist())
    record = {'frame_id': frame_id, 'tick': world.tick, 'time_s': world.time,
        'wrist': path.name, 'wrist_sha256': digest(path), 'overview': overview.name,
        'overview_sha256': digest(overview), 'depth': depth_path.name, 'camera': contract,
        'review_only': True, 'renderer': 'MuJoCo software EGL RGB/depth; not photoreal training RGB'}
    write_new(root/f'{frame_id}.json', record)
    return record


def _goal(model, data, world, skill, arguments, observation, last_command=None):
    import mujoco as mj
    from scipy.optimize import least_squares
    current = np.asarray(world.joints())
    command = np.asarray(last_command if last_command is not None else current)
    if skill == 'hold':
        return command.copy()
    if skill == 'gripper':
        delta = float(arguments['delta_rad'])
        if abs(delta) > .25:
            raise ValueError('one observed gripper adjustment is limited to0.25rad')
        goal = command.copy(); goal[-1] += delta
        if not model.jnt_range[5,0] <= goal[-1] <= model.jnt_range[5,1]:
            raise ValueError('gripper request outside unchanged limits')
        return goal
    fixed = [model.geom(name).id for name in ('fixed_jaw_sph_tip2','fixed_jaw_sph_tip3')]
    point = data.geom_xpos[fixed].mean(0)
    rotation = data.xmat[model.body('gripper').id].reshape(3,3).copy()
    if skill == 'cartesian_delta':
        delta = np.asarray(arguments['delta_world_m'], dtype=float)
        if delta.shape != (3,) or not np.isfinite(delta).all() or np.linalg.norm(delta) > .010001:
            raise ValueError('one observed Cartesian adjustment limited to10mm')
        desired = point+delta
    elif skill == 'camera_pixel':
        from so101.rust_wrist_labels import unproject_pixel
        uv = np.asarray(arguments['uv_normalized'], dtype=float)
        if uv.shape != (2,) or np.any(uv < 0) or np.any(uv >= 1):
            raise ValueError('teacher must choose a valid pixel from the actual image')
        depth = np.load(observation['_root']/observation['depth'])
        pixel = uv*[640,480]
        distance = float(depth[int(pixel[1]), int(pixel[0])])
        if not math.isfinite(distance) or not .01 <= distance <= .4:
            raise ValueError('selected camera depth outside bounded workspace')
        offset = np.asarray(arguments.get('offset_world_m', [0,0,0]), dtype=float)
        if offset.shape != (3,) or np.linalg.norm(offset) > .015:
            raise ValueError('bounded teacher-selected contact offset limited to15mm')
        # A teacher-selected RGB-D pixel, not an object-pose lookup or auto-snap.
        desired = unproject_pixel(observation['camera'], pixel, distance)+offset
        delta = desired-point
        desired = point+delta*min(1., .01/max(np.linalg.norm(delta),1e-12))
    else:
        raise ValueError('unknown bounded teacher skill')
    def residual(arm):
        data.qpos[:6] = np.r_[arm,command[-1]]
        mj.mj_kinematics(model,data); mj.mj_fwdPosition(model,data)
        return np.r_[(data.geom_xpos[fixed].mean(0)-desired)*100.,
                     (data.xmat[model.body('gripper').id].reshape(3,3)-rotation).ravel()]
    fit=least_squares(residual,current[:5],bounds=(model.jnt_range[:5,0]+1e-5,model.jnt_range[:5,1]-1e-5),max_nfev=100)
    if not fit.success or np.linalg.norm(residual(fit.x)[:3]) > .05:
        raise ValueError('bounded observed move has no accurate IK solution')
    goal=np.r_[fit.x,command[-1]]
    if max(abs(goal[:5]-current[:5])) > .20:
        raise ValueError('observed move requires excessive joint jump')
    return goal


def act(root: Path, observed_frame: str, skill: str, arguments: dict, reason: str):
    import mujoco as mj
    from so101.robot_table_clearance import robot_table_clearance
    scene, events, world, model, data = _load(root)
    number=len(events)+1; latest=f'observation-{number-1:03d}'
    if observed_frame != latest or not reason.strip():
        raise ValueError('a fresh inspected image and public teacher rationale are required')
    observation_path=root/f'{observed_frame}.json'
    # Initial image was rendered before this helper existed; its metadata can be
    # created via observe without advancing a single native tick.
    if not observation_path.exists():
        observation=observe(root, observed_frame+'-calibrated',world,model,data,scene['mapping'])
    else:
        observation=json.loads(observation_path.read_text())
    if digest(root/observation['wrist']) != observation['wrist_sha256']:
        raise ValueError('observed image hash mismatch')
    observation['_root']=root
    start=np.asarray(world.joints())
    previous_command=start.copy()
    if events:
        previous_rows=[json.loads(line) for line in (root/events[-1]['frames']).read_text().splitlines()]
        previous_command=np.asarray(previous_rows[-1]['action']['joint_targets_rad'])
    goal=_goal(model,data,world,skill,arguments,observation,previous_command)
    if skill != 'gripper':
        start[-1]=previous_command[-1]  # Preserve commanded pinch; do not silently release on arm motion.
    duration=float(arguments.get('duration_s',.6))
    if not .1 <= duration <= 1.5:
        raise ValueError('one teacher decision duration limited to0.1..1.5seconds')
    intervals=max(1,math.ceil(duration*10)); ticks=round(.1/world.dt)
    for index in range(1,intervals+1):
        data.qpos[:6]=start+(goal-start)*index/intervals
        mj.mj_kinematics(model,data);mj.mj_fwdPosition(model,data)
        if robot_table_clearance(model,data)['minimum_clearance_m'] < .0005:
            raise ValueError('planned teacher move would violate whole-arm table clearance; no motion executed')
    folder=root/f'decision-{number:03d}';folder.mkdir(exist_ok=False)
    decision={'decision_id':number,'observed_frame_id':observed_frame,'observed_wrist_sha256':observation['wrist_sha256'],
        'skill':skill,'arguments':arguments,'public_reason':reason,'teacher':'Oxide LM inspecting actual camera images',
        'no_object_pose_used_for_teacher_selection':True,'motor_time_pauses_do_not_advance_simulation':True}
    write_new(folder/'decision.json',decision)
    if skill=='hold': world.configure_settlement(1.,.0001)
    rows=[];status='completed'
    with (folder/'frames.jsonl').open('x') as stream:
        for index in range(1,intervals+1):
            pre=capture_state(world);command=start+(goal-start)*index/intervals;world.control(command.tolist())
            evidence=[];peak=static=0.
            for _ in range(ticks):
                world.step(1);diag=diagnostics(world,scene['target_body_id'])
                body=world.poses()[scene['mapping']['body_ids'].index(scene['target_body_id'])];arm=world.arm_poses()[4]
                evidence.append({'tick':world.tick,'target_body_id':scene['target_body_id'],
                    'relative_position_m':relative_position(body,arm),'relative_quaternion_wxyz':relative_quaternion(body,arm),
                    'jaw_loads_n':diag['jaw_loads_n'],'target_z_m':body[2],
                    'max_overlap_m':diag['max_overlap_m'],'max_static_overlap_m':diag['max_static_overlap_m']})
                peak=max(peak,diag['max_overlap_m']);static=max(static,diag['max_static_overlap_m'])
                if peak>.001 or static>.0003:
                    status='halted_unsafe';break
            diag.update(tick_evidence=evidence,all_native_ticks_checked=True,native_ticks_checked=len(evidence),
                substep_max_overlap_m=peak,substep_max_static_overlap_m=static)
            row={'index':len(rows),'decision_id':number,'phase':'teacher_'+skill,'dt_s':world.dt,'pre':pre,
                'action':{'kind':'joint_position_target','units':'radian','joint_targets_rad':command.tolist(),'ticks':len(evidence)},
                'post':capture_state(world),'diagnostics':diag}
            rows.append(row);stream.write(canonical(row)+'\n');stream.flush()
            if status!='completed':break
    snapshot=folder/'after.snapshot04';snapshot.write_bytes(bytes(world.save()));snapshot.chmod(0o644)
    observation=observe(root,f'observation-{number:03d}',world,model,data,scene['mapping'])
    result={'decision_id':number,'status':status,'skill':skill,'snapshot':str(snapshot.relative_to(root)),
        'snapshot_sha256':digest(snapshot),'frames':str((folder/'frames.jsonl').relative_to(root)),
        'observed_frame_id':observed_frame,'next_frame_id':observation['frame_id'],
        'tick':world.tick,'time_s':world.time,'settlement':world.settlement() if skill=='hold' else None}
    with (root/'teacher-events.jsonl').open('a') as stream:stream.write(canonical(result)+'\n')
    write_new(folder/'result.json',result)
    # No target poses or hidden contact outcomes are returned to select the next
    # grasp. Teacher must inspect fresh images. Independent grading uses the tape.
    return {'status':status,'next_observation':str(root/observation['wrist']),
            'overview':str(root/observation['overview']),'tick':world.tick,'time_s':world.time,
            'settled': result['settlement']['settled'] if result['settlement'] else None}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--observed-frame',required=True)
    parser.add_argument('--skill',choices=['hold','cartesian_delta','camera_pixel','gripper'],required=True)
    parser.add_argument('--arguments',required=True);parser.add_argument('--reason',required=True)
    args=parser.parse_args(argv)
    print(json.dumps(act(args.root,args.observed_frame,args.skill,json.loads(args.arguments),args.reason),indent=2))


if __name__=='__main__':main()
