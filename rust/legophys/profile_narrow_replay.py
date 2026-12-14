"""Replay logged policy commands in fresh Rust worlds; no renderer/policy substitutes.

This measures only the native component of the recorded combined-training run.
It never restores a foreign-build or Mac snapshot and makes no task-learning claim.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from legophys import __version__
import legophys._native as native
from legophys.mjcf_scene import load
from check_api import state


STAGES = ['broad_setup', 'pile_narrow_rows', 'arm_prepare', 'solver',
          'joint_projection', 'arm_geometry_projection', 'integration_pile_projection']


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def portable(host, data_root):
    marker = '/lego-canonical/'
    if marker not in host:
        raise ValueError(f'not a documented canonical-data path: {host}')
    return data_root/'lego-canonical'/host.split(marker, 1)[1]


def grader_type():
    # The deterministic grader itself only needs NumPy. Extract that exact
    # repository class to avoid importing Torch, rendering or policy machinery
    # into a native-only replay; record its source hash rather than duplicating
    # or weakening its rule implementation.
    path = Path(__file__).resolve().parents[2]/'src/so101/control_model/rust_online.py'
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RetainedLiftGrade')
    namespace = {'np': np}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['RetainedLiftGrade'], hashlib.sha256(path.read_bytes()).hexdigest()


def run(folder, data_root, output, per_tick=False):
    source_path = folder/'live_input_training.json'
    source = json.loads(source_path.read_text())
    argv = json.loads((folder/'prepared.json').read_text())['argv']
    trace_paths = [portable(argv[argv.index(flag)+1], data_root) for flag in ('--trace', '--eval-trace')]
    grade_class, grade_source_hash = grader_type()
    result = dict(kind='native logged-action replay', package_version=__version__,
                  grading_source_sha256=grade_source_hash,
                  native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                  input_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                  platform=f'{platform.system()} {platform.machine()} CPython {platform.python_version()}',
                  numpy_version=np.__version__, per_tick=per_tick, episodes=[],
                  scope='fresh portable initial qpos + recorded joint targets; native only, no Mac snapshot, rendering, policy, optimizer or learning claim')
    all_begin = perf_counter()
    for index, (episode, trace_path) in enumerate(zip(source['episodes'], trace_paths, strict=True)):
        trace = json.loads(trace_path.read_text())
        collection = trace_path.parents[2]
        xml = collection/'families'/Path(trace['entry']['root']).name/'model.xml'
        assets = collection.parents[1]/'assets/robot-model/assets'
        expected = trace['entry']['files_sha256']['model.xml']
        assert hashlib.sha256(xml.read_bytes()).hexdigest() == expected
        before_load = perf_counter()
        world, names, _, dt = load(xml, assets, episode['observations'][0]['qpos'])
        loaded = perf_counter()-before_load
        assert dt == .0005 and len(names) == 20
        initial = state(world)
        observation = episode['observations'][0]
        targets = [entity for role, entity in zip(observation['command_roles'], observation['command_entity_ids'], strict=True) if role == 'object']
        assert len(targets) == 1 and targets[0] in names
        fps = episode['transitions'][0]['grade']['required_observations']
        assert fps == round(1/(200*dt))
        grade = grade_class(names, world.poses(), targets[0], fps, world.mapping()['body_ids'])
        rows = []
        tick_digests = []
        physical_peaks = []
        for action_index, transition in enumerate(episode['transitions']):
            ticks = transition['post_tick']-transition['pre_tick']
            assert ticks == 200 and world.tick == transition['pre_tick']
            world.control(transition['joint_targets_rad'])
            before = np.asarray(world.profile())
            inner = None
            if hasattr(world, 'narrow_profile'):
                world.narrow_profile(reset=True)
            if per_tick:
                elapsed = 0.
                peak = 0.
                for _ in range(ticks):
                    # Profiling of this mode intentionally includes only each
                    # step call, not the physical/contact digest queries.
                    if hasattr(world, 'narrow_profile'):
                        world.narrow_profile(reset=True)
                    start = perf_counter()
                    current_peak = world.step(1)
                    elapsed += perf_counter()-start
                    peak = max(peak, current_peak)
                    tick_digests.append(digest((state(world), current_peak, world.solver_contact_methods())))
                # Inner counters are not meaningful after digest queries here.
            else:
                start = perf_counter()
                peak = world.step(ticks)
                elapsed = perf_counter()-start
                if hasattr(world, 'narrow_profile'):
                    inner = world.narrow_profile(reset=True)
            delta = np.asarray(world.profile())-before
            current = state(world)
            physical_peaks.append(peak)
            grade_value = grade.update(world.poses(), world.current_arm_contacts())
            # Full state includes signed body/link/joint velocities, cached and
            # cold pile/arm/self contacts, jaw loads/balance, mapping and clock.
            rows.append(dict(index=action_index, tick=world.tick, ticks=ticks,
                             step_wall_s=elapsed, native_stage_s=dict(zip(STAGES, delta.tolist(), strict=True)),
                             inner=inner, peak_m=peak, grade=grade_value,
                             full_state_digest=digest(current),
                             grade_input_digest=digest((current, peak, world.solver_contact_methods())),
                             reference_mac_post_joint_max_error_rad=float(np.max(np.abs(
                                 np.asarray(world.joints())-transition['measured_post_joints_rad'])))))
        result['episodes'].append(dict(index=index, split=episode['split'], population=len(names),
            source_xml_sha256=expected, trace_sha256=hashlib.sha256(trace_path.read_bytes()).hexdigest(),
            load_wall_s=loaded, dt=dt, initial_state_digest=digest(initial),
            rows=rows, per_tick_digests=tick_digests,
            final_state_digest=digest(state(world)), peaks_digest=digest(physical_peaks)))
    result['all_wall_s'] = perf_counter()-all_begin
    result['step_wall_s'] = sum(r['step_wall_s'] for e in result['episodes'] for r in e['rows'])
    result['native_stage_s'] = {name:sum(r['native_stage_s'][name] for e in result['episodes'] for r in e['rows']) for name in STAGES}
    result['full_physical_digest'] = digest([(e['initial_state_digest'],
        [(r['full_state_digest'], r['grade_input_digest'], r['peak_m']) for r in e['rows']], e['per_tick_digests']) for e in result['episodes']])
    result['grades_digest'] = digest([[r['grade'] for r in e['rows']] for e in result['episodes']])
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'episodes'}))
    if result['episodes'][0]['rows'][0]['inner']:
        total = {}
        counts = {}
        for episode in result['episodes']:
            for row in episode['rows']:
                for name, value in row['inner']['stages'].items():
                    target = total.setdefault(name, dict(calls=0, wall_s=0.))
                    target['calls'] += value['calls']
                    target['wall_s'] += value['wall_s']
                for name, value in row['inner'].items():
                    if name not in ('enabled', 'scope', 'stages'):
                        counts[name] = counts.get(name, 0) + value
        print(json.dumps(dict(inner_stages=total, inner_counts=counts)))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--data-root', type=Path, default=Path('/mnt/dockyard/lego-robot-data'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--per-tick', action='store_true')
    args = parser.parse_args()
    run(args.folder, args.data_root, args.output, args.per_tick)
