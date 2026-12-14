"""Pinned native observational ledger qualification. Never loads old snapshots."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import legophys._native as native
from legophys import World
from legophys.mjcf_scene import load

from audit_support_force import balance, digest, physical
from check_catalog import manifest


def net(ledger, body):
    impulse, moment = np.zeros(3), np.zeros(3)
    for row in ledger['pairs']:
        if row['b']['body_id'] == body:
            impulse += row['impulse_on_b_world_ns']
            moment += row['moment_on_b_about_reference_world_nms']
        if row['a']['body_id'] == body:
            impulse -= row['impulse_on_b_world_ns']
            moment += row['moment_on_a_about_reference_world_nms']
    return impulse, moment


def body_balance(before, after, props, body, dt, ledger):
    j, m = net(ledger, body)
    b = dict(body_poses_xyz_wxyz=[before['body_poses_xyz_wxyz'][body-1]],
             body_velocities_m_s_rad_s=[before['body_velocities_m_s_rad_s'][body-1]])
    a = dict(body_poses_xyz_wxyz=[after['body_poses_xyz_wxyz'][body-1]],
             body_velocities_m_s_rad_s=[after['body_velocities_m_s_rad_s'][body-1]])
    residual = balance(b, a, props, dt, j, m)
    return {k:np.asarray(v).tolist() for k,v in residual.items()}


def expected_coverage(ledger):
    assert ledger['body_velocity_impulses_complete']
    assert ledger['arm_final_pass_observed']
    assert ledger['arm_rows_registered'] == ledger['arm_rows_final_recorded']
    assert ledger['arm_metadata_misses'] == ledger['dropped_records'] == 0
    assert not ledger['full_arm_momentum_complete']
    assert not ledger['static_reaction_impulses_complete']
    assert not ledger['physical_angular_conservation_validated']
    assert not ledger['hardware_validated']


def teacher(root, baseline_path, output):
    episode = json.loads((root/'episode-teacher.json').read_text())
    baseline = json.loads(baseline_path.read_text())
    frames = [json.loads(v) for v in (root/'full-actual-frames.jsonl').read_text().splitlines()]
    initial = episode['initial_state']
    q = initial['joint_positions_rad']+sum(initial['body_poses_xyz_wxyz'], [])
    counters, maxima, arrays, events, hashes = collections.Counter(), collections.defaultdict(float), collections.defaultdict(list), [], []
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        def fresh(enabled):
            w, _, _, _ = load(root/'model.xml', Path(episode['scene']['assets'][0]['path']).parent, q)
            assert physical(w) == initial
            w.configure_impulse_ledger(enabled)
            return w
        off, on = fresh(False), fresh(True)
        props = on.body_mass_properties()[0]
        previous = initial
        for frame in frames:
            assert physical(on) == frame['pre'] and physical(off) == frame['pre']
            off.control(frame['action']['joint_targets_rad'])
            on.control(frame['action']['joint_targets_rad'])
            for expected in frame['diagnostics']['tick_evidence']:
                before = previous
                p0, p1 = off.step(1), on.step(1)
                after = physical(on)
                assert physical(off) == after and p0 == p1
                def signature(w, peak):
                    return digest((physical(w), w.contacts(), w.arm_contacts(), w.support_impulses(1), w.jaw_loads(1), w.jaw_balance(), peak))
                h = signature(on, p1)
                assert h == signature(off, p0) == baseline['per_tick_digests'][on.tick-1]
                assert on.jaw_loads(1) == expected['jaw_loads_n']
                hashes.append(h)
                raw = on.impulse_ledger(1)['last_native_interval']
                expected_coverage(raw)
                assert (raw['pre_tick'], raw['post_tick'], raw['dt_s']) == (on.tick-1, on.tick, on.dt)
                residual = body_balance(before, after, props, 1, on.dt, raw)
                for name in ('linear_unexplained_ns','frozen_inertia_angular_unexplained_nms','physical_angular_unexplained_nms','orientation_transport_nms'):
                    value = float(np.linalg.norm(residual[name]))
                    maxima[name] = max(maxima[name], value)
                    arrays[name].append(residual[name])
                pile_z = 0.
                jaw = np.zeros(2)
                for row in raw['pairs']:
                    counters[row['producer']] += 1
                    if row['phase'] == 'solver_final' and row['producer'].startswith('pile_'):
                        if row['b']['body_id'] == 1: pile_z += row['impulse_on_b_world_ns'][2]
                        if row['a']['body_id'] == 1: pile_z -= row['impulse_on_b_world_ns'][2]
                    if row['producer'] == 'arm_body_native_solver' and row['b']['body_id'] == 1:
                        link = row['a']['link_id']
                        load_n = float(np.dot(row['normal_world'],row['impulse_on_b_world_ns']))/on.dt
                        if link in (4,5) and row['signed_gap_m'] <= .0001 and load_n > 1e-5:
                            jaw[link-4] += load_n
                maxima['legacy_pile_z_error_ns'] = max(maxima['legacy_pile_z_error_ns'], abs(pile_z-sum(v for _,v in on.support_impulses(1))*.00267006731413*.001))
                maxima['legacy_jaw_error_n'] = max(maxima['legacy_jaw_error_n'], float(np.max(abs(jaw-on.jaw_loads(1)))))
                if on.tick in (1,57,58,25633,28601,30000,31000,32600):
                    saved = on.save()
                    assert on.impulse_ledger(1)['last_native_interval'] == raw and on.save() == saved
                    events.append(dict(tick=on.tick, ledger=raw, residual=residual))
                previous = after
            assert physical(on) == frame['post']
        assert len(hashes) == 32600
        assert maxima['linear_unexplained_ns'] < 1e-12
        assert maxima['frozen_inertia_angular_unexplained_nms'] < 1e-14
        assert maxima['legacy_pile_z_error_ns'] < 1e-15
        assert maxima['legacy_jaw_error_n'] < 1e-10
    result = dict(kind='actual004 full-tape ledger observation qualification', exact_original_on_off_ticks=len(hashes),
        exact_recorded_pre_post_transitions=len(frames), public_digest=digest(hashes), native_sha256=identity(),
        producers=dict(counters), maxima=dict(maxima), events=events,
        no_foreign_snapshot_input=True, force_grade_flags_changed=False,
        scope='complete recorded dynamic-body velocity impulses; static unpaired-arm reactions/full-arm momentum/physical angular integration remain explicitly unvalidated')
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output.with_suffix('.npz'), **arrays)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'events'}), flush=True)
    return result


def identity():
    return hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()


def controls(original_synthetic, original_pairs, output):
    baseline = json.loads(original_synthetic.read_text())
    pair_baseline = json.loads(original_pairs.read_text())
    records = []
    specs = [(c['name'], c['ticks'], c['per_tick_digests']) for c in baseline['cases']]
    specs.append(('pair', 1500, pair_baseline['per_tick_digests']))
    total = 0
    for name, ticks, expected in specs:
        m = manifest()
        quaternion = [1.,0.,0.,0.]
        if name == 'table_double_mass':
            m['inertial']['mass_kg'] *= 2
            m['inertial']['diagonal_kg_m2'] = [v*2 for v in m['inertial']['diagonal_kg_m2']]
        if name == 'table_tilted':
            axis = np.array([1.,2.,3.])/np.sqrt(14)
            quaternion = [float(np.cos(.37)), *(axis*np.sin(.37)).tolist()]
            m['inertial']['center_of_mass_m'] = [.001,-.0005,.001]
            m['shapes'][0]['half_extents_m'] = [.005,.007,.004]
        def fresh(enabled):
            if name == 'pair':
                lower, upper = manifest(), manifest()
                lower['part_id'], upper['part_id'] = 'lower4g', 'upper8g'
                upper['inertial']['mass_kg'] *= 2
                upper['inertial']['diagonal_kg_m2'] = [v*2 for v in upper['inertial']['diagonal_kg_m2']]
                w = World.from_catalog_part(json.dumps(lower), xyz=[0,0,.002])
                assert w.add_catalog_part(json.dumps(upper), [.001,-.001,.020], [1,0,0,0]) == 2
            else:
                w = World.from_catalog_part(json.dumps(m), xyz=[0,0,1. if name=='freefall' else .04], wxyz=quaternion)
            w.configure_impulse_ledger(enabled)
            return w
        off, on = fresh(False), fresh(True)
        properties = on.body_mass_properties()
        maxima = collections.defaultdict(float)
        forces, events = [], []
        previous = physical(on)
        for tick in range(ticks):
            before = previous
            p0,p1 = off.step(1),on.step(1)
            after = physical(on)
            assert physical(off)==after and p0==p1
            def sig(w,peak):
                if name == 'pair':
                    reported={i:dict(w.support_impulses(i)) for i in (0,1,2)}
                    return digest((physical(w),w.contacts(),reported,peak))
                return digest((physical(w),w.contacts(),w.support_impulses(1),w.support_impulses(0),peak))
            assert sig(off,p0)==sig(on,p1)==expected[tick]
            ledger=on.impulse_ledger()['last_native_interval']
            assert ledger['body_velocity_impulses_complete'] and ledger['static_reaction_impulses_complete']
            assert not ledger['arm_present'] and ledger['missing_producers']==[]
            assert ledger['dropped_records']==0 and not ledger['physical_angular_conservation_validated']
            assert ledger['actuation']==[] and ledger['joint_changes']==[]
            body_forces=[]
            for i,props in enumerate(properties,1):
                r=body_balance(before,after,props,i,on.dt,ledger)
                maxima['linear_ns']=max(maxima['linear_ns'],float(np.linalg.norm(r['linear_unexplained_ns'])))
                maxima['frozen_angular_nms']=max(maxima['frozen_angular_nms'],float(np.linalg.norm(r['frozen_inertia_angular_unexplained_nms'])))
                maxima['physical_angular_nms']=max(maxima['physical_angular_nms'],float(np.linalg.norm(r['physical_angular_unexplained_nms'])))
                maxima['orientation_transport_nms']=max(maxima['orientation_transport_nms'],float(np.linalg.norm(r['orientation_transport_nms'])))
                j,_=net(ledger,i)
                body_forces.append(j[2]/on.dt)
            forces.append(body_forces)
            total_j,total_world_m=np.zeros(3),np.zeros(3)
            for pair in ledger['pairs']:
                j=np.array(pair['impulse_on_b_world_ns'])
                ma=np.array(pair['moment_on_a_about_reference_world_nms'])
                mb=np.array(pair['moment_on_b_about_reference_world_nms'])
                total_j += -j+j
                total_world_m += ma+np.cross(pair['moment_reference_a_world_m'],-j)+mb+np.cross(pair['moment_reference_b_world_m'],j)
                assert pair['a']['kind'] in ('static','pile') and pair['b']['kind']=='pile'
            maxima['internal_origin_moment_nms']=max(maxima['internal_origin_moment_nms'],float(np.linalg.norm(total_world_m)))
            if tick in (0,ticks-1):
                saved=on.save()
                assert on.impulse_ledger()['last_native_interval']==ledger and on.save()==saved
                events.append(dict(tick=on.tick,ledger=ledger))
            previous=after
        assert maxima['linear_ns']<1e-12 and maxima['frozen_angular_nms']<1e-14
        late=np.mean(forces[-250:],axis=0).tolist()
        if name=='freefall': assert np.max(np.abs(forces))==0
        # Observe lifecycle invalidation without a foreign snapshot or new quality setting.
        status=on.impulse_ledger()
        saved=on.save()
        try: on.reset(b'not a snapshot')
        except ValueError: pass
        else: raise AssertionError('invalid reset accepted')
        assert on.impulse_ledger()==status and on.save()==saved
        epoch=status['epoch']
        spawn=on.add_catalog_part(json.dumps(manifest()), [.1,0,.05], [1,0,0,0])
        assert on.impulse_ledger()['epoch']>epoch and on.impulse_ledger()['last_native_interval'] is None
        on.step(1)
        fresh=on.impulse_ledger(spawn)['last_native_interval']
        assert fresh['dynamic_body_count']==len(properties)+1 and fresh['body_velocity_impulses_complete']
        assert fresh['pairs']==[] and len(fresh['gravity'])==1
        on.clear_impulse_ledger()
        assert on.impulse_ledger()['enabled'] and on.impulse_ledger()['last_native_interval'] is None
        on.configure_impulse_ledger(False)
        on.step(1)
        assert not on.impulse_ledger()['enabled'] and on.impulse_ledger()['last_native_interval'] is None
        total+=ticks
        records.append(dict(name=name,exact_original_on_off_ticks=ticks,body_masses_kg=[p['mass_kg'] for p in properties],
            maxima=dict(maxima),last250_dynamic_forces_z_n=late,lifecycle_spawn_clear_disable_and_failed_reset=True,events=events))
    result=dict(kind='fresh solid ledger force/unit/endpoint/lifecycle controls',native_sha256=identity(),
        exact_original_on_off_ticks=total,cases=records,foreign_snapshot_input=False,hardware_force_validated=False)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({**{k:v for k,v in result.items() if k!='cases'},'cases':[{k:v for k,v in c.items() if k!='events'} for c in records]}),flush=True)
    return result


class PickObserver:
    def __init__(self, wrapped, enabled, events):
        self._world, self._enabled, self._events = wrapped, enabled, events
        self._pick_start = None
        self._world.configure_impulse_ledger(enabled)
    def __getattr__(self, name):
        return getattr(self._world, name)
    def start_pick(self, *args, **kwargs):
        self._world.start_pick(*args, **kwargs)
        self._pick_start = self._world.tick
    def step(self, count):
        selected = self._enabled and self._pick_start is not None and count == 1 and self._world.tick-self._pick_start in (1265,1266,1267)
        if selected:
            before = physical(self._world)
        peak = self._world.step(count)
        if selected:
            body = self._world.pick_state()[0]
            raw = self._world.impulse_ledger(body)['last_native_interval']
            expected_coverage(raw)
            props = self._world.body_mass_properties()[body-1]
            residual = body_balance(before, physical(self._world), props, body, self._world.dt, raw)
            assert np.linalg.norm(residual['linear_unexplained_ns']) < 1e-12
            assert np.linalg.norm(residual['frozen_inertia_angular_unexplained_nms']) < 1e-14
            self._events.append(dict(pick_step=self._world.tick-self._pick_start-1, ledger=raw, residual=residual))
        return peak


def grasp(fixture, robot, baseline_path, output):
    import diagnose_paired_grasp as runner
    baseline = json.loads(baseline_path.read_text())
    original = runner.World
    reports, events = [], []
    try:
        for enabled in (False, True):
            class Factory:
                @staticmethod
                def primitive_3001():
                    return PickObserver(World.primitive_3001(), enabled, events)
            runner.World = Factory
            report = runner.replay(fixture, robot, output.with_name(output.stem+('-on.json' if enabled else '-off.json')))
            assert report['per_tick_digests'] == baseline['per_tick_digests']
            assert report['target'] == 52 and not report['passed']
            assert report['maximum_slip_m'] == baseline['maximum_slip_m']
            reports.append(report)
    finally:
        runner.World = original
    assert reports[0]['per_tick_digests'] == reports[1]['per_tick_digests'] and len(events)==3
    result = dict(kind='preserved primitive grasp ledger observation qualification', native_sha256=identity(),
        exact_original_on_off_ticks=5000, target=52, original_failure_preserved=True,
        maximum_slip_m=reports[1]['maximum_slip_m'], original_unchanged_gate=reports[1]['gate'],
        producer_checkpoint_events=events, foreign_snapshot_input=False)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'producer_checkpoint_events'}), flush=True)
    return result


def solid(folder, baseline_path, output):
    import profile_narrow_replay as runner
    original = runner.load
    baseline = json.loads(baseline_path.read_text())
    reports = []
    try:
        for enabled in (False,True):
            def observed(*args, **kwargs):
                value = original(*args, **kwargs)
                value[0].configure_impulse_ledger(enabled)
                return value
            runner.load = observed
            report = runner.run(folder, Path('/mnt/dockyard/lego-robot-data'),
                output.with_name(output.stem+('-on.json' if enabled else '-off.json')), True)
            assert report['full_physical_digest'] == baseline['full_physical_digest']
            assert report['grades_digest'] == baseline['grades_digest']
            for a,b in zip(report['episodes'],baseline['episodes'],strict=True):
                assert a['per_tick_digests']==b['per_tick_digests']
                assert [r['grade'] for r in a['rows']]==[r['grade'] for r in b['rows']]
            reports.append(report)
    finally:
        runner.load = original
    result = dict(kind='solid action tape ledger observation qualification', native_sha256=identity(),
        exact_original_on_off_ticks=2800, exact_actual_grade_dicts=14,
        physical_digest=reports[0]['full_physical_digest'], grades_digest=reports[0]['grades_digest'], foreign_snapshot_input=False)
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('scenario', choices=('teacher','grasp','solid','controls'))
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--robot', type=Path)
    parser.add_argument('--native-sha', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert identity() == args.native_sha, 'New native must be exactly pinned before qualification'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.scenario == 'teacher': teacher(args.input,args.baseline,args.output)
    elif args.scenario == 'grasp': grasp(args.input,args.robot,args.baseline,args.output)
    elif args.scenario == 'controls': controls(args.input,args.baseline,args.output)
    else: solid(args.input,args.baseline,args.output)
