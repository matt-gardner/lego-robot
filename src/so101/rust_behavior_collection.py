"""Versioned, interactive four-command Rust collection, never a motor policy.

Each act still requires the LM to open fresh images and select ONE bounded skill.
A trajectory groups separately observed decisions prospectively, not old HOLD
windows. Private state is used by qualification only, not for action selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

from so101.control_model.command import BaseCommand
from so101.rust_camera_teacher import NATIVE_SHA, act, observe, observe_side
from so101.rust_demonstrations import (
    append_catalog_body, camera_and_visuals, canonical, capture_state,
    catalog_cell_vertices, digest, family_split, runtime_identity,
    validate_transition, write_new,
)

SCHEMA = 'rust-lm-behavior-trajectories-v2'
TEMPLATE_SHA = '192dc9f799df034c4a03b0bda5cb5b31ef50c732b9218bfb61c3218e3ab9836b'
STANDBY = [.0404321206487788, -.2333700320628445, .33856751952655617,
           1.4655988393311672, 1.6599079622971378, 1.2]
# Simulator geometry/visibility completion, not a hardware force certificate.
RUBRIC = dict(version='command-geometry-v1', max_overlap_m=.001,
              max_static_overlap_m=.0003, lift_m=.01, air_gap_m=.005,
              verification_s=1., relative_slip_m=.001,
              destination_tolerance_m=.01, push_min_displacement_m=.005,
              resting_speed_m_s=.003, view_min_pixels=20,
              view_border_px=8, view_camera_translation_m=.001)


def load(path):
    return json.loads(Path(path).read_text())


def prepare(root: Path, data_root: Path, seed: int, part_id: str = '3005', standby_offset_m=(0., 0., 0.)):
    """Fresh independent world; no historical snapshot or command tape is used."""
    import mujoco as mj
    from legophys.mjcf_scene import load as load_world

    identity = runtime_identity()
    if identity['package_version'] != '0.4.0' or identity['native_sha256'] != NATIVE_SHA:
        raise ValueError('requires explicitly qualified original Rust0.4 build')
    template = data_root/'lego-canonical/piles/sft/50d51bd1-continuous-grasp-v2-unwalled/families/pile_0001-01e402dc2401/model.xml'
    assets = data_root/'lego-canonical/piles/assets/robot-model/assets'
    part_path = data_root/f'outputs/rust-catalog-v1/release-007/parts/{part_id}/part.json'
    if digest(template) != TEMPLATE_SHA:
        raise ValueError('source robot template changed')
    part = load(part_path)
    offset = np.asarray(standby_offset_m, dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all() or np.linalg.norm(offset) > .08:
        raise ValueError('fixed independent reset offset must be finite and within80mm')
    family = hashlib.sha256(canonical(dict(schema=SCHEMA, seed=seed,
        template=TEMPLATE_SHA, part=digest(part_path), standby_offset_m=offset.tolist())).encode()).hexdigest()
    split = family_split([dict(episode_id='scene', family_id=family)])
    split = 'validation' if split['episodes']['validation'] else 'train'
    root.mkdir(parents=True, exist_ok=False, mode=0o755)
    write_new(root/'family-freeze.json', dict(schema=SCHEMA, family_id=family,
        seed=seed, part_id=part_id, part_sha256=digest(part_path), split=split,
        standby_offset_m=offset.tolist(), frozen_before_world_initialization=True, rubric=RUBRIC,
        selection='consecutive caller-selected seed; no outcome-based split selection'))
    tree = ET.parse(template)
    tree.find('compiler').set('meshdir', str(assets))
    worldbody, asset = tree.find('worldbody'), tree.find('asset')
    for child in list(worldbody):
        if child.tag == 'body' and (child.find('freejoint') is not None or child.find("joint[@type='free']") is not None):
            worldbody.remove(child)
    used = {g.get('mesh') for g in tree.findall('.//geom') if g.get('mesh')}
    for mesh in list(asset.findall('mesh')):
        if mesh.get('name', Path(mesh.get('file', '')).stem) not in used:
            asset.remove(mesh)
    vertices = []
    for shape in part['shapes']:
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, np.array(shape['pose']['quat'], dtype=float))
        vertices.extend((catalog_cell_vertices(shape) @ rotation.reshape(3, 3).T + shape['pose']['xyz']).tolist())
    low = np.asarray(vertices).min(0)
    rng = np.random.default_rng(seed)
    xyz = [float(rng.uniform(.215, .245)), float(rng.uniform(-.005, .025)), float(.001-low[2])]
    yaw = float(rng.uniform(-.3, .3))
    append_catalog_body(worldbody, asset, 'target_0', part, xyz, [math.cos(yaw/2), 0, 0, math.sin(yaw/2)])
    xml = root/'model.xml'
    with xml.open('x') as stream:
        stream.write(ET.tostring(tree.getroot(), encoding='unicode'))
    xml.chmod(0o644)
    model = mj.MjModel.from_xml_path(str(xml))
    state = mj.MjData(model)
    state.qpos[:6] = STANDBY
    mj.mj_kinematics(model, state)
    mj.mj_fwdPosition(model, state)
    if np.any(offset):
        from scipy.optimize import least_squares

        tips = [model.geom(name).id for name in ('fixed_jaw_sph_tip2', 'fixed_jaw_sph_tip3')]
        desired = state.geom_xpos[tips].mean(0)+offset
        rotation = state.xmat[model.body('gripper').id].reshape(3, 3).copy()
        def residual(arm):
            state.qpos[:5] = arm
            mj.mj_kinematics(model, state)
            mj.mj_fwdPosition(model, state)
            return np.r_[(state.geom_xpos[tips].mean(0)-desired)*100.,
                (state.xmat[model.body('gripper').id].reshape(3, 3)-rotation).ravel()]
        fit = least_squares(residual, STANDBY[:5],
            bounds=(model.jnt_range[:5, 0]+1e-5, model.jnt_range[:5, 1]-1e-5), max_nfev=200)
        if not fit.success or np.linalg.norm(residual(fit.x)[:3]) > .05:
            raise ValueError('independent fixed reset cannot be reached accurately')
    from so101.robot_table_clearance import robot_table_clearance
    clearance = robot_table_clearance(model, state)['minimum_clearance_m']
    if clearance < .0005:
        raise ValueError('independent reset violates whole-arm table clearance')
    world, _, _, _ = load_world(xml, assets, state.qpos.copy())
    if world.tick != 0:
        raise ValueError('initialization advanced physical time')
    snapshot = root/'initial.snapshot04'
    snapshot.write_bytes(bytes(world.save()))
    snapshot.chmod(0o644)
    visuals = camera_and_visuals(xml, assets, ['target_0'])
    side = dict(lookat_m=[.225, .015, .035], distance_m=.24, azimuth_deg=180, elevation_deg=-15)
    scene = dict(schema=SCHEMA, family_id=family, frozen_family_split=split,
        family_freeze_sha256=digest(root/'family-freeze.json'), seed=seed,
        physics=identity, mapping=world.mapping(), dt_s=world.dt,
        target_body_id=world.mapping()['body_ids'][0], target_body_name='target_0',
        initial_snapshot=dict(path=snapshot.name, sha256=digest(snapshot)),
        initial_state=capture_state(world), scene_xml_path=str(xml), scene_xml_sha256=digest(xml),
        source_part_manifest=str(part_path), source_part_manifest_sha256=digest(part_path),
        source_robot_template=str(template), source_robot_template_sha256=TEMPLATE_SHA,
        source_usage='geometry only; fixed independent standby; no scripted or replayed task commands',
        standby_offset_m=offset.tolist(), initial_robot_table_clearance_m=clearance,
        initial_command_status='unknown; never use measured initial state as previous command',
        side_review_camera=side, scene_assets=visuals['assets'], camera_contract=visuals['camera'],
        decision_limit=128, collection_contract=SCHEMA, motor_limits_unchanged=True,
        wrapper_sha256=digest(Path(__file__).with_name('rust_camera_teacher.py')),
        producer_sha256=digest(Path(__file__)),
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        review_only=True, admitted=False)
    write_new(root/'scene.json', scene)
    observe(root, 'observation-000', world, model, state, world.mapping())
    observe_side(root, 'observation-000-side-contact', world, model, state, world.mapping(), side)
    return dict(root=str(root), family=family, split=split, tick=world.tick,
        images=[str(root/f'observation-000-{v}.png') for v in ('wrist', 'overview', 'side-contact')])


def continue_world(parent, root, expected_scene_sha256):
    """Explicit same-state segment after terminal failure; no prefix replay/reset."""
    import mujoco as mj
    from legophys import World

    if digest(parent/'scene.json') != expected_scene_sha256:
        raise ValueError('continuation parent scene changed')
    scene = load(parent/'scene.json')
    if scene.get('collection_contract') != SCHEMA:
        raise ValueError('this continuation is for NEW v2 worlds only, not historical001..005')
    identity = runtime_identity()
    if identity['native_sha256'] != NATIVE_SHA or scene['physics'] != identity:
        raise ValueError('continuation requires exact same original04 runtime identity')
    for path in parent.glob('command-*/command.json'):
        if not (path.parent/'qualification.json').exists():
            raise ValueError('finish and retain every parent attempt before continuation')
    parent_events = events(parent)
    require_journaled_decisions(parent, parent_events)
    completed = [e for e in parent_events if 'snapshot' in e]
    if parent_events and parent_events[-1]['status'] not in ('completed', 'rejected_before_motion'):
        raise ValueError('unsafe/ambiguous parent must remain stopped; no automatic continuation')
    if completed and completed[-1]['status'] != 'completed':
        raise ValueError('last actual parent snapshot is unsafe; preserve it and stop')
    if not completed:
        raise ValueError('no executed parent state to continue')
    event = completed[-1]
    snapshot = parent/event['snapshot']
    if digest(snapshot) != event['snapshot_sha256']:
        raise ValueError('parent snapshot changed')
    if digest(Path(scene['scene_xml_path'])) != scene['scene_xml_sha256']:
        raise ValueError('parent compiled scene changed')
    world = World.restore(snapshot.read_bytes())
    prior_rows = [json.loads(line) for line in (parent/event['frames']).read_text().splitlines()]
    root.mkdir(parents=True, exist_ok=False, mode=0o755)
    copied = root/'initial.snapshot04'
    copied.write_bytes(snapshot.read_bytes())
    copied.chmod(0o644)
    (root/'family-freeze.json').write_bytes((parent/'family-freeze.json').read_bytes())
    (root/'family-freeze.json').chmod(0o644)
    scene.update(initial_snapshot=dict(path=copied.name, sha256=digest(copied)),
        initial_state=capture_state(world), continuation_initial_command=prior_rows[-1]['action']['joint_targets_rad'],
        continuation_parent=dict(path=str(parent), scene_sha256=expected_scene_sha256,
            events_sha256=digest(parent/'teacher-events.jsonl'), snapshot_sha256=digest(snapshot),
            starting_tick=world.tick, reset_performed=False, prefix_replayed=False,
            prior_failed_attempts_remain_in_denominator=True),
        producer_sha256=digest(Path(__file__)),
        continuation_producer_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        wrapper_sha256=digest(Path(__file__).with_name('rust_camera_teacher.py')))
    write_new(root/'scene.json', scene)
    model = mj.MjModel.from_xml_path(scene['scene_xml_path'])
    data = mj.MjData(model)
    observe(root, 'observation-000', world, model, data, scene['mapping'])
    observe_side(root, 'observation-000-side-contact', world, model, data, scene['mapping'], scene['side_review_camera'])
    return dict(root=str(root), tick=world.tick, time_s=world.time, reset_performed=False,
        prior_failed_attempts_preserved=True, family_id=scene['family_id'], split=scene['frozen_family_split'])


def require_journaled_decisions(root, recorded_events):
    """Never turn an interrupted partial decision into a silently omitted prefix."""
    journaled = {e['decision_id'] for e in recorded_events if 'decision_id' in e}
    actual = {int(p.name.split('-')[1]) for p in root.glob('decision-[0-9][0-9][0-9]') if p.is_dir()}
    if actual-journaled:
        raise ValueError('unjournaled partial decision; preserve evidence and stop, no success or continuation')


def events(root):
    path = root/'teacher-events.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def begin(root: Path, command: dict, max_decisions: int = 64):
    scene = load(root/'scene.json')
    if scene['schema'] != SCHEMA:
        raise ValueError('never regroup or relabel historical v1 records')
    command = BaseCommand.from_dict(command)
    command.require_scene(scene['family_id'], 'wrist_cam')
    selected_targets = [e for e in command.entities if e.role in ('object', 'reference')]
    if any(e.entity_id != scene['target_body_name'] for e in selected_targets):
        raise ValueError('this single-object producer cannot qualify unknown targets')
    if command.phrase == 'view' and len(selected_targets) != 1:
        raise ValueError('this scene contains one view target; multi-target scenes are not implemented')
    if not 1 <= max_decisions <= 128:
        raise ValueError('command must have a bounded decision budget')
    previous = sorted(root.glob('command-*/command.json'))
    for path in previous:
        if not (path.parent/'qualification.json').exists():
            raise ValueError('finish the open command before starting another')
    current = events(root)
    if current and current[-1]['status'] != 'completed':
        raise ValueError('cannot begin after an unsafe/rejected terminal event')
    frame = load(root/f'observation-{len(current):03d}.json')
    if not math.isclose(command.source_timestamp, frame['time_s'], abs_tol=1e-9):
        raise ValueError('command must reference the actual current camera timestamp')
    folder = root/f'command-{len(previous)+1:03d}'
    folder.mkdir(exist_ok=False)
    record = dict(schema=SCHEMA, command=command.to_dict(), family_id=scene['family_id'],
        split=scene['frozen_family_split'], first_event=len(current), max_decisions=max_decisions,
        start_frame=frame['frame_id'], start_tick=frame['tick'], rubric=RUBRIC,
        source_scene_sha256=digest(root/'scene.json'),
        grouping='prospective complete command, multiple separately inspected bounded LM decisions',
        prior_commands='only actual preceding rows within this command; no bootstrap/padding',
        destination_world_m=None, review_images_are_training_inputs=False)
    if command.phrase == 'place':
        record['initial_hold_evidence'] = None
        if previous:
            path = previous[-1].parent/'qualification.json'
            prior = load(path)
            if prior['phrase'] == 'grasp' and prior['status'] == 'success':
                terminal = load(root/f"{prior['terminal_image']['frame_id']}.json")
                if terminal['tick'] == frame['tick']:
                    record['initial_hold_evidence'] = dict(path=str(path), sha256=digest(path),
                        scope='immediately preceding independently qualified grasp at exact same state')
    if command.phrase == 'view':
        record['view_goal'] = dict(version='acquire-centered-target-v1',
            center_uv=[.5, .5], maximum_normalized_radius=.08,
            minimum_visible_pixels=100, must_initially_fail=True)
    # Destination is a visually selected RGB-D region, frozen before motor action.
    destinations = [e for e in command.entities if e.role == 'destination']
    if destinations:
        from so101.rust_wrist_labels import unproject_pixel
        entity = destinations[0]
        if entity.camera_depth_m is None:
            raise ValueError('destination requires measured camera depth at selected pixel')
        record['destination_world_m'] = unproject_pixel(frame['camera'],
            np.asarray(entity.box_cxcywhr[:2])*[640, 480], entity.camera_depth_m).tolist()
    write_new(folder/'command.json', record)
    return dict(command_folder=str(folder), phrase=command.phrase, first_event=len(current))


def command_act(root, observed_frame, skill, arguments, reason):
    pending = [p for p in sorted(root.glob('command-*/command.json')) if not (p.parent/'qualification.json').exists()]
    if len(pending) != 1:
        raise ValueError('one prospective command must be open')
    record = load(pending[0])
    if len(events(root))-record['first_event'] >= record['max_decisions']:
        raise ValueError('command decision budget exhausted; finish with truthful outcome')
    return act(root, observed_frame, skill, arguments, reason)


def consumer_starts(rows, eligible, history=4, horizon=50):
    """Prior action of EACH history state must be real and inside this trajectory."""
    if len(rows) != len(eligible):
        raise ValueError('mask length mismatch')
    starts = []
    for index in range(history, len(rows)-horizon+1):
        # Includes i-history, the command immediately preceding the oldest state.
        if all(eligible[index-history:index+horizon]):
            starts.append(index)
    return dict(history_steps=history, action_targets=horizon,
                complete_target_shape=[horizon, 6], starts=starts,
                structurally_compatible_starts=len(starts),
                training_ready_starts=0,
                pending=['live training renderer binding', 'consumer dataset integration',
                         'explicit admission and sensor/label qualification'])


def materialize_sample(rows, index, history=4, horizon=50):
    """Unnormalized state/action contract for live-render consumers, no RGB files."""
    starts = consumer_starts(rows, [True]*len(rows), history, horizon)['starts']
    if index not in starts:
        raise ValueError('incomplete real previous-command/history/full-target dependency')
    contexts = []
    for ordinal in range(index-history+1, index+1):
        if canonical(rows[ordinal-1]['post']) != canonical(rows[ordinal]['pre']):
            raise ValueError('previous command belongs to a discontinuous state')
        contexts.append(dict(state=rows[ordinal]['pre'],
            previous_command_rad=rows[ordinal-1]['action']['joint_targets_rad'],
            source_row=ordinal, previous_command_source_row=ordinal-1))
    targets = [row['action']['joint_targets_rad'] for row in rows[index:index+horizon]]
    array = np.asarray(targets)
    if array.shape != (horizon, 6) or not np.isfinite(array).all():
        raise ValueError('expected full real50x6 targets, never padding')
    return dict(history=contexts, action_targets_rad=targets, target_source_rows=list(range(index, index+horizon)),
        render_input='exact recorded portable state, live original-quality wrist renderer',
        normalized=False, training_ready=False)


def table_plane(model, data):
    """Use the actual compiled table frame, including body and geom transforms."""
    import mujoco as mj

    geom = model.geom('table').id
    if model.geom_type[geom] != mj.mjtGeom.mjGEOM_PLANE:
        raise ValueError('table qualifier requires the actual named plane, not a z0 assumption')
    return dict(geom_name='table', position_m=data.geom_xpos[geom].tolist(),
                normal_world=data.geom_xmat[geom].reshape(3, 3)[:, 2].tolist())


def plane_clearance(vertices, plane):
    vertices = np.asarray(vertices, dtype=float)
    normal = np.asarray(plane['normal_world'])
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError('plane clearance requires finite actual geometry vertices')
    if not math.isclose(float(np.linalg.norm(normal)), 1., abs_tol=1e-8):
        raise ValueError('plane normal must be unit length')
    return float(((vertices-np.asarray(plane['position_m'])) @ normal).min())


def geometry_measurements(root, rows, scene, command):
    """Independent exact compiled cell geometry, fresh FK and raster segmentation.

    This is deliberately separate from LM action selection. Segmentation is never
    returned by the action tool, and solver loads are not called physical forces.
    """
    import mujoco as mj
    from so101.rust_wrist_labels import apply_state

    model = mj.MjModel.from_xml_path(scene['scene_xml_path'])
    data = mj.MjData(model)
    body = model.body(scene['target_body_name']).id
    geoms = np.flatnonzero(model.geom_bodyid == body)
    mapping = scene['mapping']
    target = mapping['body_ids'].index(scene['target_body_id'])
    states = [rows[0]['pre']] + [r['post'] for r in rows]
    positions, gaps, speeds, camera_positions = [], [], [], []
    for state in states:
        apply_state(model, data, state, mapping)
        vertices = []
        for geom in geoms:
            if model.geom_type[geom] == mj.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[geom]
                start = model.mesh_vertadr[mesh]
                local = model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
            elif model.geom_type[geom] == mj.mjtGeom.mjGEOM_BOX:
                local = catalog_cell_vertices(dict(kind='box', half_extents_m=model.geom_size[geom].tolist()))
            else:
                raise ValueError('unsupported target geometry in independent qualifier')
            vertices.extend(local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom])
        positions.append(state['body_poses_xyz_wxyz'][target][:3])
        speeds.append(float(np.linalg.norm(state['body_velocities_m_s_rad_s'][target][:3])))
        gaps.append(plane_clearance(vertices, table_plane(model, data)))
        camera_positions.append(data.cam_xpos[model.camera('wrist_cam').id].copy())
    visibility = []
    renderer = mj.Renderer(model, height=480, width=640)
    try:
        renderer.enable_segmentation_rendering()
        for state in (states[0], states[-1]):
            apply_state(model, data, state, mapping)
            renderer.update_scene(data, camera='wrist_cam')
            segmentation = renderer.render()
            mask = np.isin(segmentation[:, :, 0], geoms) & (segmentation[:, :, 1] == mj.mjtObj.mjOBJ_GEOM)
            y, x = np.where(mask)
            box = [int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1] if len(x) else None
            visibility.append(dict(pixels=int(mask.sum()), box_xyxy=box))
    finally:
        renderer.close()
    return dict(positions_m=positions, table_gap_m=gaps, speeds_m_s=speeds,
        initial_visible_target_pixels=visibility[0]['pixels'], initial_visible_box_xyxy=visibility[0]['box_xyxy'],
        final_visible_target_pixels=visibility[1]['pixels'], final_visible_box_xyxy=visibility[1]['box_xyxy'],
        camera_translation_m=float(np.linalg.norm(camera_positions[-1]-camera_positions[0])),
        table_plane=table_plane(model, data),
        scope='actual state endpoints exact compiled cells and transformed compiled table plane; final actual raster segmentation; NOT calibrated force',
        position_sampling='10Hz state endpoints; cold overlap guards additionally check EVERY native tick')


def view_goal_met(measurements, prefix, goal):
    box = measurements[f'{prefix}_visible_box_xyxy']
    if not box or measurements[f'{prefix}_visible_target_pixels'] < goal['minimum_visible_pixels']:
        return False
    center = (np.asarray(box[:2])+np.asarray(box[2:]))/[1280, 960]
    return bool(np.linalg.norm(center-np.asarray(goal['center_uv'])) <= goal['maximum_normalized_radius'])


def completion(phrase, rows, measurements, destination, visually_confirmed, view_goal=None):
    """Three-valued checks: missing evidence is unresolved, never waived."""
    r = RUBRIC
    safe = all(row['diagnostics']['all_native_ticks_checked'] and
        row['diagnostics']['substep_max_overlap_m'] <= r['max_overlap_m'] and
        row['diagnostics']['substep_max_static_overlap_m'] <= r['max_static_overlap_m'] for row in rows)
    times = [rows[0]['pre']['time_s']] + [row['post']['time_s'] for row in rows]
    tail = [i for i, t in enumerate(times) if t >= times[-1]-r['verification_s']-1e-9]
    positions = np.asarray(measurements['positions_m'])
    checks = dict(native_tick_geometry_safe=safe, fresh_lm_terminal_image_confirmed=visually_confirmed)
    sustained = times[-1]-times[0] >= r['verification_s']
    if phrase == 'view':
        box = measurements['final_visible_box_xyxy']
        checks.update(target_visible=measurements['final_visible_target_pixels'] >= r['view_min_pixels'],
            target_inside_image=bool(box and box[0] >= r['view_border_px'] and box[1] >= r['view_border_px'] and
                box[2] <= 640-r['view_border_px'] and box[3] <= 480-r['view_border_px']),
            active_camera_motion=measurements['camera_translation_m'] >= r['view_camera_translation_m'],
            prospective_goal_frozen=view_goal is not None,
            meaningful_goal_initially_unmet=(not view_goal_met(measurements, 'initial', view_goal)) if view_goal else None,
            requested_framing_achieved=view_goal_met(measurements, 'final', view_goal) if view_goal else None)
    elif phrase == 'grasp':
        relative = [e['relative_position_m'] for row in rows if row['post']['time_s'] > times[-1]-1.
                    for e in row['diagnostics']['tick_evidence']]
        slip = max((float(np.linalg.norm(np.asarray(p)-relative[0])) for p in relative), default=math.inf)
        bilateral = all(min(e['jaw_loads_n']) > 1e-5 for row in rows if row['post']['time_s'] > times[-1]-1.
                        for e in row['diagnostics']['tick_evidence'])
        checks.update(lift_10mm=bool(positions[-1, 2]-positions[0, 2] >= r['lift_m']),
            sustained_geometric_air_gap=bool(sustained and min(measurements['table_gap_m'][i] for i in tail) >= r['air_gap_m']),
            bilateral_solver_contact=bool(relative and bilateral),
            relative_position_stable=bool(relative and slip <= r['relative_slip_m']))
        native = [e for row in rows if row['post']['time_s'] > times[-1]-r['verification_s']+1e-9
                  for e in row['diagnostics']['tick_evidence']]
        checks['native_tick_air_gap_verified'] = (bool(sustained and all(
            e['release_geometry']['target_table_plane_gap_m'] >= r['air_gap_m'] for e in native))
            if native and all('release_geometry' in e for e in native) else None)
    elif phrase in ('push', 'place'):
        checks['destination_measured'] = destination is not None
        checks['at_destination'] = (bool(np.linalg.norm(positions[-1, :2]-np.asarray(destination)[:2]) <= r['destination_tolerance_m'])
                                     if destination is not None else None)
        checks['resting_at_end'] = bool(sustained and max(measurements['speeds_m_s'][i] for i in tail) <= r['resting_speed_m_s'])
        if phrase == 'push':
            checks['object_moved_5mm'] = bool(np.linalg.norm(positions[-1, :2]-positions[0, :2]) >= r['push_min_displacement_m'])
            native = [e for row in rows for e in row['diagnostics']['tick_evidence']]
            checks['no_lift'] = (bool(max(measurements['table_gap_m']) < r['air_gap_m'] and all(
                e['release_geometry']['target_table_plane_gap_m'] < r['air_gap_m'] for e in native))
                if native and all('release_geometry' in e for e in native) else None)
        else:
            checks['started_held_off_table'] = (bool(measurements['table_gap_m'][0] >= r['air_gap_m'])
                if measurements.get('initial_hold_verified') is True else None)
            checks['released_on_table'] = bool(abs(measurements['table_gap_m'][-1]) <= .001)
            # Every native tick in the final verification window needs positive
            # separation, not merely an absent cold overlap or zero solver load.
            ticks = [e for row in rows if row['post']['time_s'] > times[-1]-r['verification_s']+1e-9
                     for e in row['diagnostics']['tick_evidence']]
            complete = bool(ticks) and all('release_geometry' in e for e in ticks)
            proven = complete and sustained and all(
                min(e['release_geometry']['target_jaw_separation_lower_bounds_m']) >= .001 for e in ticks)
            # Overlapping AABBs are inconclusive, not proof of actual jaw contact.
            checks['released_from_both_jaws'] = True if proven else None
    else:
        raise ValueError('unsupported command')
    status = 'failed' if any(v is False for v in checks.values()) else 'unresolved' if any(v is None for v in checks.values()) else 'success'
    return dict(status=status, checks=checks, success_definition='command-geometry-v1, not physical-force qualification',
                calibrated_force_grade='unresolved', generic_full_task_force_grade=False)


def finish(root: Path, folder: Path, terminal_frame: str, reason: str, visually_confirmed: bool):
    scene, record = load(root/'scene.json'), load(folder/'command.json')
    if record['source_scene_sha256'] != digest(root/'scene.json') or record['rubric'] != RUBRIC:
        raise ValueError('scene or frozen rubric changed')
    current = events(root)
    require_journaled_decisions(root, current)
    expected_frame = current[-1].get('next_frame_id', current[-1].get('observed_frame_id')) if current else record['start_frame']
    if terminal_frame != expected_frame or not reason.strip():
        raise ValueError('inspect fresh terminal image and give actual visual outcome')
    selected = current[record['first_event']:]
    if not selected:
        raise ValueError('no executed decisions')
    rows, sources, previous = [], [], None
    for event in selected:
        if 'frames' not in event:
            continue
        path = root/event['frames']
        sources.append(dict(path=str(path.relative_to(root)), sha256=digest(path)))
        for line in path.read_text().splitlines():
            row = json.loads(line)
            validate_transition(row, scene['mapping'], previous)
            rows.append(row)
            previous = row['post']
    if not rows:
        raise ValueError('no actual state/action transitions')
    measurements = geometry_measurements(root, rows, scene, record)
    hold = record.get('initial_hold_evidence')
    measurements['initial_hold_verified'] = bool(hold and digest(Path(hold['path'])) == hold['sha256'])
    result = completion(record['command']['phrase'], rows, measurements,
                        record['destination_world_m'], visually_confirmed, record.get('view_goal'))
    if any(e['status'] != 'completed' for e in selected):
        result['status'] = 'failed'
        result['checks']['all_decisions_completed'] = False
    metadata = load(root/f'{terminal_frame}.json')
    if digest(root/metadata['wrist']) != metadata['wrist_sha256']:
        raise ValueError('terminal image changed')
    eligible = [result['status'] == 'success']*len(rows)
    result.update(schema=SCHEMA, qualifier_source_sha256=digest(Path(__file__)),
        command_sha256=digest(folder/'command.json'),
        command_id=record['command']['command_id'], phrase=record['command']['phrase'],
        family_id=record['family_id'], split=record['split'], attempt_denominator=1,
        requested_decisions=len(selected), executed_decisions=sum('frames' in event for event in selected),
        rejected_decisions=sum(event['status'] == 'rejected_before_motion' for event in selected),
        state_action_transitions=len(rows), source_frames=sources,
        terminal_image=dict(frame_id=terminal_frame, sha256=metadata['wrist_sha256'], public_visual_reason=reason),
        measurements=measurements, consumer=consumer_starts(rows, eligible),
        admitted=False, training_images='must be rendered live from these exact states; no review PNG inputs')
    write_new(folder/'qualification.json', result)
    return {k: result[k] for k in ('status', 'phrase', 'executed_decisions', 'state_action_transitions', 'checks', 'consumer')}


def summarize_population(root):
    """Every prospective command counts, including open/failed/smoke attempts."""
    population = {phrase: dict(attempts=0, success=0, failed=0, unresolved=0, open=0,
        smoke_only=0, structurally_compatible_starts=0, training_ready_starts=0)
        for phrase in ('grasp', 'push', 'view', 'place')}
    for path in sorted(root.glob('seed-*/command-*/command.json')):
        command = load(path)
        phrase = command['command']['phrase']
        bucket = population[phrase]
        bucket['attempts'] += 1
        qualification = path.parent/'qualification.json'
        if not qualification.exists():
            bucket['open'] += 1
            continue
        result = load(qualification)
        if phrase == 'view' and not command.get('view_goal'):
            bucket['smoke_only'] += 1
            continue
        bucket[result['status']] += 1
        bucket['structurally_compatible_starts'] += result['consumer']['structurally_compatible_starts']
        bucket['training_ready_starts'] += result['consumer']['training_ready_starts']
    return dict(schema=SCHEMA, population=population,
        denominator='one prospectively opened command trajectory, not decisions/rows/windows',
        target_per_command=200, target_is_goal_not_measured_count=True,
        old_v1_attempts='untouched and excluded from this NEW v2 population; never relabeled',
        source_sha256=digest(Path(__file__)))


def export_consumer_contract(root, folder, output):
    qualification = load(folder/'qualification.json')
    command = load(folder/'command.json')
    if qualification['status'] != 'success':
        raise ValueError('failed/unresolved attempts remain in denominator, not positive samples')
    if command['command']['phrase'] == 'view' and not command.get('view_goal'):
        raise ValueError('legacy view smoke is not useful positive data')
    rows = []
    scene = load(root/'scene.json')
    previous = None
    for source in qualification['source_frames']:
        path = root/source['path']
        if digest(path) != source['sha256']:
            raise ValueError('qualified source tape changed')
        for line in path.read_text().splitlines():
            row = json.loads(line)
            validate_transition(row, scene['mapping'], previous)
            rows.append(row)
            previous = row['post']
    starts = qualification['consumer']['starts']
    if starts != consumer_starts(rows, [True]*len(rows))['starts']:
        raise ValueError('qualified sample population changed')
    output.mkdir(parents=True, exist_ok=False, mode=0o755)
    samples = output/'state-target-contract.jsonl'
    with samples.open('x') as stream:
        for index in starts:
            sample = materialize_sample(rows, index)
            sample.update(command=command['command'], family_id=command['family_id'], split=command['split'])
            stream.write(canonical(sample)+'\n')
    samples.chmod(0o644)
    receipt = dict(schema='rust-lm-live-consumer-contract-v1',
        qualification=dict(path=str(folder/'qualification.json'), sha256=digest(folder/'qualification.json')),
        command=dict(path=str(folder/'command.json'), sha256=digest(folder/'command.json')),
        source_scene=dict(path=str(root/'scene.json'), sha256=digest(root/'scene.json')),
        samples=dict(path=samples.name, sha256=digest(samples)),
        structural_full50_starts=len(starts), training_ready_starts=0,
        history_steps=4, action_targets=50, previous_commands='actual prior commands only',
        review_pngs_used=False, weights_or_normalization_changed=False, admitted=False,
        source_sha256=digest(Path(__file__)))
    write_new(output/'contract.json', receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    sub = parser.add_subparsers(dest='operation', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--data-root', type=Path, default=Path('/mnt/dockyard/lego-robot-data'))
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--part-id', default='3005')
    p.add_argument('--standby-offset-m', type=float, nargs=3, default=(0., 0., 0.))
    p = sub.add_parser('continue')
    p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--expected-scene-sha256', required=True)
    p = sub.add_parser('begin')
    p.add_argument('--command', type=Path, required=True)
    p.add_argument('--max-decisions', type=int, default=64)
    p = sub.add_parser('act')
    p.add_argument('--observed-frame', required=True)
    p.add_argument('--skill', choices=['hold', 'cartesian_delta', 'camera_pixel', 'gripper', 'rotate_wrist'], required=True)
    p.add_argument('--arguments', required=True)
    p.add_argument('--reason', required=True)
    p = sub.add_parser('finish')
    p.add_argument('--folder', type=Path, required=True)
    p.add_argument('--terminal-frame', required=True)
    p.add_argument('--reason', required=True)
    p.add_argument('--visually-confirmed', action='store_true')
    sub.add_parser('summary')
    p = sub.add_parser('export-consumer')
    p.add_argument('--folder', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.operation == 'prepare':
        result = prepare(args.root, args.data_root, args.seed, args.part_id, args.standby_offset_m)
    elif args.operation == 'continue':
        result = continue_world(args.parent, args.root, args.expected_scene_sha256)
    elif args.operation == 'begin':
        result = begin(args.root, load(args.command), args.max_decisions)
    elif args.operation == 'act':
        result = command_act(args.root, args.observed_frame, args.skill, json.loads(args.arguments), args.reason)
    elif args.operation == 'finish':
        result = finish(args.root, args.folder, args.terminal_frame, args.reason, args.visually_confirmed)
    elif args.operation == 'export-consumer':
        result = export_consumer_contract(args.root, args.folder, args.output)
    else:
        result = summarize_population(args.root)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
