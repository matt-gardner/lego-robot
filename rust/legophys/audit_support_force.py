"""Read-only force-evidence audit; no grader/force threshold or dynamics changes.

Fresh portable worlds only. Solver wrenches are internal evidence, not calibrated
hardware sensors. Missing projection impulses remain unexplained residuals.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import platform
from unittest.mock import patch

import mujoco as mj
import numpy as np
import legophys._native as native
from legophys import World, __version__
from legophys.mjcf_scene import load

from check_catalog import manifest
from diagnose_paired_grasp import rotation

REFERENCE_KG = .00267006731413
ORIGINAL = 'a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177'
DIAGNOSTIC = 'b362607952f93aa1284eb8f4bc3b5241e953da2b8a3388ee5f480a4478fc332c'
ANNULAR_SOLID_CONTROL = '5c5249970db0f4f8f39b31b787c17e08874a254b73956f33937142ae5efba4fc'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def physical(w):
    return dict(tick=w.tick, time_s=w.time, body_poses_xyz_wxyz=w.poses(),
        body_velocities_m_s_rad_s=w.velocities(), joint_positions_rad=w.joints(),
        joint_velocities_rad_s=w.joint_velocities(), arm_poses_xyz_wxyz=w.arm_poses(),
        arm_velocities_m_s_rad_s=w.arm_velocities())


def tensor(pose, props):
    r = rotation(pose[3:])
    return r@np.array(props['tensor_kg_m2'])@r.T


def com(pose, props):
    return np.array(pose[:3])+rotation(pose[3:])@props['center_of_mass_m']


def stats(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return dict(population=0)
    return dict(population=len(a), min=np.min(a, axis=0).tolist(), mean=np.mean(a, axis=0).tolist(),
                max=np.max(a, axis=0).tolist(), max_norm=float(np.max(np.linalg.norm(a, axis=-1))) if a.ndim > 1 else float(np.max(np.abs(a))))


def arm_wrench(rows, before, props, dt):
    if not rows:
        return dict(j=np.zeros(3), moment=np.zeros(3), normal=np.zeros(3), tangent=np.zeros(3),
                    jaw=np.zeros(2), q5=np.zeros(4), gaps=[], duplicate_slots=0,
                    duplicate_points=0, duplicate_loaded_points=0)
    body_com = com(before['body_poses_xyz_wxyz'][0], props)
    frames = np.asarray(before['arm_poses_xyz_wxyz'])
    rotations = np.array([rotation(p[3:]) for p in frames])
    links = np.array([r['link_id'] for r in rows])
    target = np.array([r['body_id'] == 1 for r in rows])
    j = np.array([r['solver_impulse_world_ns'] for r in rows])
    angular = np.array([r['solver_angular_impulse_world_nms'] for r in rows])
    n = np.array([r['normal_world'] for r in rows])
    local = np.array([r['point_link_m'] for r in rows])
    points = frames[links, :3]+np.einsum('nij,nj->ni', rotations[links], local)
    normal_scalar = np.einsum('ni,ni->n', j, n)
    normal = n*normal_scalar[:, None]
    tangent = j-normal
    jaw = np.zeros(2)
    q5 = np.zeros(4)
    for link in (4, 5):
        mask = (links == link) & target & (np.array([r['signed_gap_m'] for r in rows]) <= .0001)
        loads = normal_scalar/dt
        jaw[link-4] = np.sum(loads[mask & (loads > 1e-5)])
    mask = links == 5
    if np.any(mask):
        axis = rotations[5, :, 2]
        jv = np.cross(axis, points[mask]-frames[5, :3])
        q5[0] = -np.sum(jv*normal[mask])/dt
        q5[1] = -np.sum(jv*tangent[mask])/dt
        q5[2] = -float(np.sum(angular[mask]@axis))/dt
        # Native balance[8] uses its Jacobian in MILLIMETRES: raw channel Nmm.
        q5[3] = np.sum(normal_scalar[mask]*np.abs(np.einsum('ni,ni->n', jv, n[mask])))*1000/dt
    own = [r for r in rows if r['body_id'] == 1]
    slots = [tuple(r['row_slot']) for r in own]
    points_key = [(r['link_id'], tuple(r['point_link_m']), tuple(r['normal_world'])) for r in own]
    loaded_key = [(r['link_id'], tuple(r['point_link_m']), tuple(r['normal_world']))
        for r, f in zip(rows, normal_scalar) if r['body_id'] == 1 and f/dt > 1e-5 and r['signed_gap_m'] <= .0001]
    return dict(j=j[target].sum(axis=0), moment=(np.cross(points-body_com, j)+angular)[target].sum(axis=0),
        normal=normal[target].sum(axis=0), tangent=tangent[target].sum(axis=0), jaw=jaw, q5=q5,
        gaps=[(r['link_id'], r['signed_gap_m'], float(f/dt)) for r,f in zip(rows, normal_scalar) if r['body_id'] == 1],
        duplicate_slots=len(slots)-len(set(slots)), duplicate_points=len(points_key)-len(set(points_key)),
        duplicate_loaded_points=len(loaded_key)-len(set(loaded_key)))


def balance(before, after, props, dt, impulse, moment):
    p0, p1 = before['body_poses_xyz_wxyz'][0], after['body_poses_xyz_wxyz'][0]
    v0, v1 = np.array(before['body_velocities_m_s_rad_s'][0]), np.array(after['body_velocities_m_s_rad_s'][0])
    mass = props['mass_kg']
    gravity = np.array([0., 0., -mass*9.81*dt])
    i0, i1 = tensor(p0, props), tensor(p1, props)
    delta_p = mass*(v1[:3]-v0[:3])
    frozen_delta_l = i0@(v1[3:]-v0[3:])
    orientation_transport = (i1-i0)@v1[3:]
    return dict(delta_p_ns=delta_p, gravity_ns=gravity,
        linear_unexplained_ns=delta_p-gravity-impulse,
        frozen_inertia_angular_unexplained_nms=frozen_delta_l-moment,
        physical_angular_unexplained_nms=i1@v1[3:]-i0@v0[3:]-moment,
        orientation_transport_nms=orientation_transport,
        post_velocity_pose_increment_residual_m=com(p1, props)-com(p0, props)-v1[:3]*dt)


def teacher(root, output, instrument):
    identity = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    assert identity == (DIAGNOSTIC if instrument else ORIGINAL)
    episode = json.loads((root/'episode-teacher.json').read_text())
    frames = [json.loads(line) for line in (root/'full-actual-frames.jsonl').read_text().splitlines()]
    assert hashlib.sha256((root/'model.xml').read_bytes()).hexdigest() == episode['scene']['xml_sha256']
    for asset in episode['scene']['assets']:
        assert hashlib.sha256(Path(asset['path']).read_bytes()).hexdigest() == asset['sha256']
    initial = episode['initial_state']
    assert not np.any(initial['body_velocities_m_s_rad_s']) and not np.any(initial['joint_velocities_rad_s'])
    q = initial['joint_positions_rad']+sum(initial['body_poses_xyz_wxyz'], [])
    window = collections.defaultdict(lambda: collections.defaultdict(list))
    traces, hashes, events = collections.defaultdict(list), [], []
    max_tick_load_error = 0.
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        world, _, _, _ = load(root/'model.xml', Path(episode['scene']['assets'][0]['path']).parent, q)
        assert world.mapping() == episode['mapping'] and physical(world) == initial
        props = world.body_mass_properties()[0]
        assert world.dt == .0005 and world.mapping()['body_ids'] == [1]
        for frame in frames:
            assert physical(world) == frame['pre']
            target = frame['action']['joint_targets_rad']
            world.control(target)
            evidence = frame['diagnostics']['tick_evidence']
            assert len(evidence) == frame['action']['ticks']
            for expected in evidence:
                before = physical(world)
                peak = world.step(1)
                after = physical(world)
                assert world.tick == expected['tick']
                assert target == expected['native_command_input_rad']
                loads, support, jb = world.jaw_loads(1), world.support_impulses(1), world.jaw_balance()
                error = float(np.max(np.abs(np.array(loads)-expected['jaw_loads_n'])))
                max_tick_load_error = max(max_tick_load_error, error)
                assert loads == expected['jaw_loads_n'] and world.poses()[0][2] == expected['target_z_m']
                hashes.append(digest((after, world.contacts(), world.arm_contacts(), support, loads, jb, peak)))
                key = str(frame['decision_id'])
                for name, value in (('tick', world.tick), ('jaw_loads_n', loads),
                    ('support_z_normalized', sum(v for _,v in support)), ('jaw_balance', jb)):
                    window[key][name].append(value)
                traces['jaw_loads_n'].append(loads)
                traces['support_z_normalized'].append(sum(v for _,v in support))
                if instrument:
                    all_rows = world.cached_arm_contact_geometry()
                    rows = [r for r in all_rows if r['body_id'] == 1]
                    wrench = arm_wrench(all_rows, before, props, world.dt)
                    quantities = balance(before, after, props, world.dt, wrench['j'], wrench['moment'])
                    # Pile vectors/torques are unavailable in this04 diagnostic.
                    # Restrict later closure interpretation to empty-pile-cache ticks.
                    quantities['arm_impulse_ns'] = wrench['j']
                    quantities['arm_normal_impulse_ns'] = wrench['normal']
                    quantities['arm_tangent_impulse_ns'] = wrench['tangent']
                    quantities['arm_moment_nms'] = wrench['moment']
                    quantities['linear_z_remainder_after_cached_pile_ns'] = quantities['linear_unexplained_ns'][2]-sum(v for _,v in support)*REFERENCE_KG*.001
                    quantities['jaw_recompute_error_n'] = wrench['jaw']-loads
                    quantities['q5_reaction_error_nm'] = wrench['q5'][:3]-np.array(jb[4:7])
                    quantities['q5_raw_channel8_error_nmm'] = wrench['q5'][3]-jb[8]
                    quantities['duplicate_slots'] = wrench['duplicate_slots']
                    quantities['duplicate_points'] = wrench['duplicate_points']
                    quantities['duplicate_loaded_points'] = wrench['duplicate_loaded_points']
                    quantities['arm_rows'] = len(rows)
                    quantities['static_arm_rows'] = sum(r['body_id'] == 0 for r in all_rows)
                    quantities['pile_pairs'] = len(support)
                    quantities['loaded_gap_minmax_m'] = ([min(g[1] for g in wrench['gaps'] if g[2] > 1e-5),
                        max(g[1] for g in wrench['gaps'] if g[2] > 1e-5)] if any(g[2] > 1e-5 for g in wrench['gaps']) else [0., 0.])
                    for name, value in quantities.items():
                        window[key][name].append(np.asarray(value).tolist())
                        traces[name].append(np.asarray(value).tolist())
                    if world.tick in (1, 56, 57, 58, 2000, 21001, 22200, 25632, 25633, 25634,
                                      25764, 25767, 25769, 25788, 28601, 30000, 31000, 32600):
                        events.append(dict(tick=world.tick, decision=frame['decision_id'], before=before, after=after,
                            jaw_loads_n=loads, support_impulses=support, jaw_balance=jb, rows=rows,
                            other_arm_rows=[r for r in all_rows if r['body_id'] != 1],
                            momentum={k:np.asarray(v).tolist() for k,v in quantities.items()},
                            cold_current_arm_contacts=world.current_arm_contacts()))
            assert physical(world) == frame['post']
    summaries = {key:{name:stats(value) for name,value in values.items()} for key,values in window.items()}
    result = dict(kind='read-only actual004 force evidence audit', instrument=instrument,
        native_sha256=identity, package_version=__version__, python=platform.python_version(),
        episode_sha256=hashlib.sha256((root/'episode-teacher.json').read_bytes()).hexdigest(),
        tape_sha256=hashlib.sha256((root/'full-actual-frames.jsonl').read_bytes()).hexdigest(),
        ticks=len(hashes), transitions=len(frames), all_pre_post_exact=True,
        all_tick_jaw_loads_and_z_exact=True, maximum_recorded_jaw_error_n=max_tick_load_error,
        public_physical_contact_digest=digest(hashes), per_tick_digests=hashes,
        mass_properties=props, windows=summaries, events=events,
        scope='internal solver model only; missing pile vectors and projection velocity impulses are NOT silently inferred/certified. No hardware sensor or grading/admission change. Fresh XML+portable zero-velocity initial state; no snapshot input.')
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output.with_suffix('.npz'), **traces)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('windows', 'events', 'per_tick_digests')}), flush=True)
    return result


def synthetic(output, instrument):
    identity = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    assert identity == (ANNULAR_SOLID_CONTROL if instrument else ORIGINAL)
    cases = []
    for name, scale, tilted, ticks in (('freefall', 1., False, 200),
            ('table', 1., False, 1500), ('table_double_mass', 2., False, 1500),
            ('table_tilted', 1., True, 1500)):
        m = manifest()
        m['inertial']['mass_kg'] *= scale
        m['inertial']['diagonal_kg_m2'] = [v*scale for v in m['inertial']['diagonal_kg_m2']]
        quaternion = [1., 0., 0., 0.]
        if tilted:
            axis = np.array([1., 2., 3.])/np.sqrt(14)
            quaternion = [float(np.cos(.37)), *(axis*np.sin(.37)).tolist()]
            m['inertial']['center_of_mass_m'] = [.001, -.0005, .001]
            m['shapes'][0]['half_extents_m'] = [.005, .007, .004]
        w = World.from_catalog_part(json.dumps(m), xyz=[0, 0, 1. if name == 'freefall' else .04], wxyz=quaternion)
        props = w.body_mass_properties()[0]
        arrays, hashes, events = collections.defaultdict(list), [], []
        query_checks = 0
        for index in range(ticks):
            before = physical(w)
            peak = w.step(1)
            after = physical(w)
            saved = w.save() if index in (0, ticks-1) else None
            support = w.support_impulses(1)
            reverse = w.support_impulses(0)
            assert sum(v for _,v in support) == -sum(v for _,v in reverse)
            quantities = dict(legacy_support_z_ns=sum(v for _,v in support)*REFERENCE_KG*.001,
                legacy_support_force_z_n=sum(v for _,v in support)*REFERENCE_KG*.001/w.dt,
                support_pairs=len(support), com_linear_speed_m_s=float(np.linalg.norm(w.velocities()[0][:3])),
                angular_speed_rad_s=float(np.linalg.norm(w.velocities()[0][3:])))
            if instrument:
                rows = w.cached_pile_contact_geometry()
                impulse, moment = np.zeros(3), np.zeros(3)
                for r in rows:
                    assert r['pair'] == [0, 1]
                    point = np.array(r['point_body1_m'])+[0, 0, -.013]
                    j = np.array(r['solver_impulse_world_ns'])
                    impulse += j
                    moment += np.cross(point-com(before['body_poses_xyz_wxyz'][0], props), j)
                quantities.update(balance(before, after, props, w.dt, impulse, moment))
                quantities['pile_impulse_ns'], quantities['pile_moment_nms'] = impulse, moment
                quantities['legacy_z_vector_error_ns'] = quantities['legacy_support_z_ns']-impulse[2]
                if index in (0, 39, 49, 99, ticks-1):
                    events.append(dict(tick=w.tick, before=before, after=after, raw_rows=rows,
                        quantities={k:np.asarray(v).tolist() for k,v in quantities.items()}))
            if saved is not None:
                assert w.save() == saved
                query_checks += 1
            for key, value in quantities.items():
                arrays[key].append(np.asarray(value).tolist())
            hashes.append(digest((after, w.contacts(), support, reverse, peak)))
        assert props['mass_kg'] > 0 and len(w.poses()) == 1 and w.tick == ticks
        if name == 'freefall':
            assert all(v == 0 for v in arrays['legacy_support_z_ns'])
            assert w.velocities()[0][2] < -1.
        cases.append(dict(name=name, ticks=ticks, dt=w.dt, mass_properties=props,
            full_public_state_contact_digest=digest(hashes), per_tick_digests=hashes,
            complete_population=1, query_snapshot_noninterference_checks=query_checks,
            all_window={k:stats(v) for k,v in arrays.items()},
            last250_window={k:stats(v[-250:]) for k,v in arrays.items()}, events=events))
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output.with_name(output.stem+'-'+name+'.npz'), **arrays)
    result = dict(kind='fresh synthetic freefall and table support force audit', native_sha256=identity,
        package_version=__version__, instrument=instrument, cases=cases,
        scope='explicit solid synthetic bodies, supplied SI mass/inertia, no annulus/source promotion, no runtime snapshot input or hardware force certification; rotating torque-free conservation not established by zero-spin freefall')
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(kind=result['kind'], native_sha256=identity,
        cases=[dict(name=c['name'], ticks=c['ticks'], mass_kg=c['mass_properties']['mass_kg'],
            late_support=c['last250_window']['legacy_support_force_z_n']) for c in cases])), flush=True)
    return result


def projection_probe(root, output):
    identity = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    assert identity in (ORIGINAL, DIAGNOSTIC)
    episode = json.loads((root/'episode-teacher.json').read_text())
    assert hashlib.sha256((root/'model.xml').read_bytes()).hexdigest() == episode['scene']['xml_sha256']
    initial = episode['initial_state']
    q = initial['joint_positions_rad']+sum(initial['body_poses_xyz_wxyz'], [])
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        w, _, _, _ = load(root/'model.xml', Path(episode['scene']['assets'][0]['path']).parent, q)
        assert physical(w) == initial
        w.control(initial['joint_positions_rad'])
        w.step(56)
        before, props = physical(w), w.body_mass_properties()[0]
        w.step(1)
        after = physical(w)
        assert w.tick == 57 and not w.support_impulses(1) and not w.arm_contacts()
        missing = balance(before, after, props, w.dt, np.zeros(3), np.zeros(3))
        assert missing['linear_unexplained_ns'][2] > 1e-4
    result = dict(kind='57-tick legacy cached-force incompleteness regression', native_sha256=identity,
        ticks=57, before=before, after=after, mass_properties=props,
        cached_support_impulses=[], cached_target_arm_contacts=[],
        momentum={k:np.asarray(v).tolist() for k,v in missing.items()},
        expected_legacy_defect=True,
        scope='Reproduces unreported late-repair reaction, not a validated force ledger or grading change. Future complete API must account for it; no foreign snapshot input.')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('before','after','mass_properties')}))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--teacher', type=Path)
    group.add_argument('--synthetic', action='store_true')
    group.add_argument('--projection-probe', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--instrument', action='store_true')
    args = parser.parse_args()
    if args.projection_probe:
        projection_probe(args.projection_probe, args.output)
    elif args.synthetic:
        synthetic(args.output, args.instrument)
    else:
        teacher(args.teacher, args.output, args.instrument)
