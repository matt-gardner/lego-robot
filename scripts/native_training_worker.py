"""Owned CPU-only Rust04 worker for the NEW synchronous two-env benchmark.

Uses the assessed framed state/history DTO. Never imports Torch or renders.
"""
from collections import deque
import hashlib
from pathlib import Path
import resource
import sys
import time
from unittest.mock import patch

import assess_rust_worker_overlap as protocol


def run():
    start = time.perf_counter()
    import legophys
    import legophys._native as native
    from legophys import World
    from legophys.mjcf_scene import load
    import mujoco
    identity = dict(package_version=legophys.__version__, native_sha256=protocol.file_sha(native.__file__))
    assert identity == dict(package_version='0.4.0', native_sha256=protocol.PINNED_NATIVE)
    fixture, _ = protocol.receive(sys.stdin.buffer)
    assert protocol.file_sha(fixture['xml']) == fixture['xml_sha256']
    with patch.object(mujoco, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        load_start = time.perf_counter()
        world, names, _, dt = load(fixture['xml'], fixture['assets'], fixture['initial_qpos'])
        load_s = time.perf_counter()-load_start
        assert dt == .0005 and len(names) == 20
        initial = protocol.state(world)
        snapshot = world.save()
        Grade, grade_source = protocol.grader_class()
        def new_grade():
            return Grade(names, initial['poses'], fixture['target'], 10, world.mapping()['body_ids'])
        grade = new_grade()
        history = deque([dict(state=initial, executed_action=None)]*4, maxlen=4)
        tape = []
        protocol.send(sys.stdout.buffer, dict(identity=identity, mapping=world.mapping(), state=initial,
            snapshot_sha256=hashlib.sha256(snapshot).hexdigest(), initial_digest=protocol.sha(initial),
            grade_source_sha256=grade_source, load_s=load_s, startup_worker_s=time.perf_counter()-start,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        while True:
            request, read_metrics = protocol.receive(sys.stdin.buffer)
            if request == {'stop': True}:
                break
            if request == {'proof': True}:
                proof_start = time.perf_counter()
                replay = World.restore(snapshot)
                assert protocol.state(replay) == initial
                replay_grade = new_grade()
                for command, expected in tape:
                    replay.control(command['joint_targets_rad'])
                    peak = replay.step(command['ticks'])
                    current = protocol.state(replay)
                    value = replay_grade.update(current['poses'], current['current_arm_contacts'])
                    assert protocol.sha(dict(state=current, grade=value, peak_m=peak)) == expected
                assert protocol.state(replay) == protocol.state(world)
                protocol.send(sys.stdout.buffer, dict(snapshot_same_build=True, exact_state_replay=True,
                    exact_grade_replay=True, exact_contact_velocity_peak_replay=True,
                    transitions=len(tape), proof_s=time.perf_counter()-proof_start))
                continue
            received_at = time.perf_counter()
            command = request['command']
            assert request['index'] == len(tape) and command['pre_tick'] == world.tick
            assert command['ticks'] == 200 and len(command['joint_targets_rad']) == 6
            world.control(command['joint_targets_rad'])
            before = world.profile()
            step_start = time.perf_counter()
            peak = world.step(command['ticks'])
            step_end = time.perf_counter()
            profile_delta = [b-a for a, b in zip(before, world.profile(), strict=True)]
            gather_start = time.perf_counter()
            current = protocol.state(world)
            value = grade.update(current['poses'], current['current_arm_contacts'])
            history.append(dict(state=current, executed_action=command['joint_targets_rad']))
            response = dict(index=request['index'], env_id=fixture['env_id'], state=current,
                history=list(history), grade=value, peak_m=peak, native_profile_delta_s=profile_delta,
                native_sha256=identity['native_sha256'])
            gather_end = time.perf_counter()
            write_metrics = protocol.send(sys.stdout.buffer, response)
            protocol.send(sys.stdout.buffer, dict(request_read=read_metrics, response_write=write_metrics,
                request_received_at=received_at, step_start=step_start, step_end=step_end,
                gather_end=gather_end, step_s=step_end-step_start, gather_s=gather_end-gather_start,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
            # Audit only after the actual response; parent barrier includes all
            # required observation data but not this worker-local proof hashing.
            tape.append((command, protocol.sha(dict(state=current, grade=value, peak_m=peak))))


if __name__ == '__main__':
    run()
