"""CPU-only two-environment process-overlap assessment; no policy or renderer.

Serial and parallel use the SAME two subprocess topology, commands, histories,
and barrier ordering. Physics always Rust. No native snapshots or GPU imports.
The parent must later render fresh images from returned states; this is not an
end-to-end training speedup measurement. All child processes are joined/cleaned.
"""
from __future__ import annotations

import argparse
import ast
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import resource
import select
import struct
import subprocess
import sys
import time

PINNED_NATIVE = 'b3d27ee76ad95b870b68bc9c8eba5c933296d8cc2f7ee38482b17252f068ef5c'
ROOT = Path(__file__).resolve().parents[1]


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_exact(stream, count, timeout=60):
    chunks = []
    deadline = time.perf_counter() + timeout
    while count:
        left = deadline - time.perf_counter()
        if left <= 0 or not select.select([stream], [], [], max(0, left))[0]:
            raise TimeoutError('worker frame timeout')
        chunk = os.read(stream.fileno(), count)
        if not chunk:
            raise EOFError('worker closed frame')
        chunks.append(chunk)
        count -= len(chunk)
    return b''.join(chunks)


def receive(stream):
    begin = time.perf_counter()
    count, = struct.unpack('!Q', read_exact(stream, 8))
    if count > 16 * 1024 * 1024:
        raise ValueError('oversize frame')
    raw = read_exact(stream, count)
    received = time.perf_counter()
    value = json.loads(raw)
    end = time.perf_counter()
    return value, dict(bytes=count, receive_wait_s=received-begin, decode_s=end-received)


def send(stream, value):
    begin = time.perf_counter()
    raw = encoded(value)
    ready = time.perf_counter()
    frame = memoryview(struct.pack('!Q', len(raw)) + raw)
    while frame:
        count = stream.write(frame)
        if count is None or count <= 0:
            raise BrokenPipeError('worker frame write failed')
        frame = frame[count:]
    stream.flush()
    end = time.perf_counter()
    return dict(bytes=len(raw), encode_s=ready-begin, write_flush_s=end-ready)


def state(world):
    """All readback needed for fresh FK/camera, grading and contact diagnostics."""
    return dict(dt=world.dt, tick=world.tick, time=world.time,
                poses=world.poses(), velocities=world.velocities(),
                joints=world.joints(), joint_velocities=world.joint_velocities(),
                arm_poses=world.arm_poses(), arm_velocities=world.arm_velocities(),
                contacts=world.contacts(), arm_contacts=world.arm_contacts(),
                self_contacts=world.self_contacts(),
                current_contacts=world.current_contacts(),
                current_arm_contacts=world.current_arm_contacts(),
                current_self_contacts=world.current_self_contacts(),
                jaw_loads=[world.jaw_loads(i) for i in range(1, len(world.poses())+1)],
                jaw_balance=world.jaw_balance(),
                solver_contact_methods=world.solver_contact_methods())


def grader_class():
    import numpy as np
    path = ROOT/'src/so101/control_model/rust_online.py'
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.ClassDef) and n.name == 'RetainedLiftGrade')
    namespace = {'np': np}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['RetainedLiftGrade'], file_sha(path)


def worker(fixture_path, env_id):
    # Native env comes from command-local PYTHONPATH, never the shared old wheel.
    start = time.perf_counter()
    import legophys
    import legophys._native as native
    from legophys.mjcf_scene import load
    import mujoco
    from unittest.mock import patch
    identity = dict(version=legophys.__version__, native_sha256=file_sha(native.__file__))
    assert identity == dict(version='0.4.0', native_sha256=PINNED_NATIVE), identity
    fixture = json.loads(fixture_path.read_text())['environments'][env_id]
    assert file_sha(fixture['xml']) == fixture['xml_sha256']
    # A hard runtime tripwire, including native MJCF compilation.
    with patch.object(mujoco, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        load_start = time.perf_counter()
        world, names, _, dt = load(fixture['xml'], fixture['assets'], fixture['initial_qpos'])
        load_s = time.perf_counter()-load_start
        assert dt == .0005 and len(names) == 20
        grade_type, grade_source = grader_class()
        grade = grade_type(names, world.poses(), fixture['target'], 10, world.mapping()['body_ids'])
        initial = state(world)
        history = deque([dict(state=initial, executed_action=None)]*4, maxlen=4)
        send(sys.stdout.buffer, dict(kind='ready', identity=identity, mapping=world.mapping(),
             state=initial, initial_digest=sha(initial), load_s=load_s,
             startup_worker_s=time.perf_counter()-start, grade_source_sha256=grade_source,
             peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        for index, expected in enumerate(fixture['commands']):
            request, read_metrics = receive(sys.stdin.buffer)
            received_at = time.perf_counter()
            assert request['index'] == index and request['command'] == expected
            assert world.tick == expected['pre_tick']
            world.control(expected['joint_targets_rad'])
            before = world.profile()
            step_start = time.perf_counter()
            peak = world.step(expected['ticks'])
            step_end = time.perf_counter()
            profile_delta = [b-a for a, b in zip(before, world.profile(), strict=True)]
            read_start = time.perf_counter()
            current = state(world)
            grade_value = grade.update(current['poses'], current['current_arm_contacts'])
            history.append(dict(state=current, executed_action=expected['joint_targets_rad']))
            response = dict(index=index, env_id=env_id, state=current, history=list(history),
                            grade=grade_value, peak_m=peak, native_profile_delta_s=profile_delta,
                            native_sha256=identity['native_sha256'])
            gathered_at = time.perf_counter()
            write_metrics = send(sys.stdout.buffer, response)
            # Separate telemetry frame avoids self-referential encoding timing.
            send(sys.stdout.buffer, dict(request_read=read_metrics, response_write=write_metrics,
                 request_received_at=received_at, step_start=step_start, step_end=step_end,
                 gather_end=gathered_at, step_s=step_end-step_start,
                 gather_s=gathered_at-read_start,
                 peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        # Explicit transport-only echo of the last real DTO. This never steps,
        # grades, acts or supplies a policy observation: isolates IPC overhead.
        while True:
            request, read_metrics = receive(sys.stdin.buffer)
            if request == {'stop': True}:
                break
            assert request['transport_probe'] is True
            write_metrics = send(sys.stdout.buffer, response)
            send(sys.stdout.buffer, dict(request_read=read_metrics, response_write=write_metrics))


def process_rss(processes):
    pids = [str(os.getpid())] + [str(p.pid) for p in processes]
    result = subprocess.run(['/bin/ps', '-o', 'pid=,rss=', '-p', ','.join(pids)],
                            check=True, capture_output=True, text=True)
    return {int(pid): int(kib)*1024 for pid, kib in
            (line.split() for line in result.stdout.splitlines())}


def portable(path, data):
    marker = '/lego-canonical/'
    if marker not in path:
        raise ValueError('expected canonical trace path')
    return data/'lego-canonical'/path.split(marker, 1)[1]


def make_fixture(sources, data):
    environments = []
    for folder in sources:
        log = folder/'live_input_training.json'
        episode = json.loads(log.read_text())['episodes'][0]
        argv = json.loads((folder/'prepared.json').read_text())['argv']
        trace_path = portable(argv[argv.index('--trace')+1], data)
        trace = json.loads(trace_path.read_text())
        collection = trace_path.parents[2]
        xml = collection/'families'/Path(trace['entry']['root']).name/'model.xml'
        observation = episode['observations'][0]
        targets = [name for role, name in zip(observation['command_roles'],
                   observation['command_entity_ids'], strict=True) if role == 'object']
        assert len(targets) == 1
        commands = [dict(pre_tick=t['pre_tick'], ticks=t['post_tick']-t['pre_tick'],
                         joint_targets_rad=t['joint_targets_rad']) for t in episode['transitions']]
        assert len(commands) == 12 and all(c['ticks'] == 200 for c in commands)
        environments.append(dict(source=str(log), source_sha256=file_sha(log),
             trace=str(trace_path), trace_sha256=file_sha(trace_path), xml=str(xml),
             xml_sha256=trace['entry']['files_sha256']['model.xml'],
             assets=str(collection.parents[1]/'assets/robot-model/assets'),
             initial_qpos=observation['qpos'], target=targets[0], commands=commands,
             commands_sha256=sha(commands)))
    return dict(kind='portable fresh-qpos fixed per-env tapes', environments=environments)


def run_condition(mode, fixture, fixture_path, native_site, output, label):
    processes, errors, ready, rows = [], [], [], []
    begin = time.perf_counter()
    try:
        env = dict(os.environ, PYTHONPATH=f'{ROOT}/src:{native_site}', PYTHONUNBUFFERED='1')
        launches = []
        for env_id in range(2):
            error = (output/f'{label}-worker{env_id}.stderr').open('wb')
            errors.append(error)
            launch = time.perf_counter()
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker',
                          '--fixture', str(fixture_path), '--env-id', str(env_id)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=error, env=env,
                          bufsize=0, cwd=ROOT)
            processes.append(process)
            launches.append(launch)
        for index, process in enumerate(processes):
            value, metrics = receive(process.stdout)
            ready.append(dict(value=value, frame=metrics,
                              launch_to_read_ready_s=time.perf_counter()-launches[index]))
        startup_s = time.perf_counter()-begin
        rss_after_ready = process_rss(processes)  # Outside barrier timing.
        for index in range(len(fixture['environments'][0]['commands'])):
            barrier_start = time.perf_counter()
            requests, responses, telemetry, frames = {}, {}, {}, {}

            def dispatch(env_id):
                request = dict(index=index, command=fixture['environments'][env_id]['commands'][index])
                requests[env_id] = send(processes[env_id].stdin, request)

            def collect(env_id):
                response, frame = receive(processes[env_id].stdout)
                report, extra = receive(processes[env_id].stdout)
                assert response['index'] == index and response['env_id'] == env_id
                responses[env_id], frames[env_id], telemetry[env_id] = response, frame, report
                frames[env_id]['telemetry'] = extra

            if mode == 'parallel':
                for env_id in range(2):
                    dispatch(env_id)
                for env_id in range(2):
                    collect(env_id)
            else:
                for env_id in range(2):
                    dispatch(env_id)
                    collect(env_id)
            barrier_s = time.perf_counter()-barrier_start
            # Only deterministic physical fields enter equality checks, not timing.
            proof_start = time.perf_counter()
            digests = {i: sha({k: responses[i][k] for k in
                       ('state', 'history', 'grade', 'peak_m', 'native_sha256')}) for i in range(2)}
            digest_proof_s = time.perf_counter()-proof_start
            intervals = [(v['step_start'], v['step_end']) for v in telemetry.values()]
            overlap = max(0., min(b for a, b in intervals)-max(a for a, b in intervals))
            rows.append(dict(index=index, barrier_s=barrier_s, step_overlap_s=overlap,
                 audit_digest_proof_s=digest_proof_s, parent_requests=requests, parent_responses=frames, child=telemetry,
                 physical_history_grade_digests=digests,
                 state_bytes={i: len(encoded(responses[i]['state'])) for i in range(2)},
                 history_bytes={i: len(encoded(responses[i]['history'])) for i in range(2)}))
        rss_after_barriers = process_rss(processes)
        transport = []
        for env_id, process in enumerate(processes):
            for probe in range(20):
                probe_start = time.perf_counter()
                tx = send(process.stdin, dict(transport_probe=True, index=probe,
                          command=fixture['environments'][env_id]['commands'][-1]))
                dto, rx = receive(process.stdout)
                report, extra = receive(process.stdout)
                elapsed = time.perf_counter()-probe_start
                assert dto == responses[env_id]
                transport.append(dict(env_id=env_id, roundtrip_s=elapsed,
                       request=tx, response=rx, child=report, telemetry=extra))
        for process in processes:
            send(process.stdin, {'stop': True})
        for process in processes:
            assert process.wait(timeout=15) == 0
        return dict(mode=mode, label=label, startup_s=startup_s, ready=ready, rows=rows,
                    transport_only_probes=transport,
                    rss_after_ready_bytes=rss_after_ready,
                    rss_after_barriers_bytes=rss_after_barriers,
                    parent_pid=os.getpid(), child_pids=[p.pid for p in processes],
                    condition_wall_s=time.perf_counter()-begin,
                    parent_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            for stream in (process.stdin, process.stdout):
                if stream:
                    stream.close()
        for error in errors:
            error.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--fixture', type=Path)
    parser.add_argument('--env-id', type=int)
    parser.add_argument('--source', type=Path, action='append')
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--native-site', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.fixture, args.env_id)
        return
    if sys.platform != 'darwin':
        raise RuntimeError('assessment RSS units/protocol currently require native Mac')
    if len(args.source or []) != 2:
        parser.error('exactly two --source folders required')
    args.output.mkdir(parents=True, exist_ok=False)
    fixture = make_fixture(args.source, args.data_root)
    fixture_path = args.output/'portable_fixture.json'
    fixture_path.write_bytes(encoded(fixture))
    result = dict(kind='CPU-only synchronous two-worker overlap assessment',
                  pinned_native_sha256=PINNED_NATIVE, fixture_sha256=file_sha(fixture_path),
                  source_sha256=file_sha(__file__), conditions=[],
                  scope='No RGB, policy, optimizer, native snapshot or learning claim. Full state + bounded four-frame state/action history; mapping once. Parent later owns fresh rendering.')
    for index, mode in enumerate(('serial', 'parallel', 'parallel', 'serial')):
        condition = run_condition(mode, fixture, fixture_path, args.native_site, args.output, f'{index}-{mode}')
        result['conditions'].append(condition)
        (args.output/'measurement.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(dict(label=condition['label'], startup_s=condition['startup_s'],
              barriers_s=sum(row['barrier_s'] for row in condition['rows']))), flush=True)
    proof_start = time.perf_counter()
    reference = result['conditions'][0]
    for condition in result['conditions'][1:]:
        assert [r['physical_history_grade_digests'] for r in condition['rows']] == [
                    r['physical_history_grade_digests'] for r in reference['rows']]
        assert [r['value']['initial_digest'] for r in condition['ready']] == [
                    r['value']['initial_digest'] for r in reference['ready']]
    result['cross_condition_proof_comparison_s'] = time.perf_counter()-proof_start
    result['all_initial_and_post_barrier_digests_exact'] = True
    (args.output/'measurement.json').write_text(json.dumps(result, indent=2)+'\n')
    print('All initial states and 96 per-env post-barrier physical/history/grade results EXACT.')


if __name__ == '__main__':
    main()
