"""Measure optional ledger cost without changing physics or restoring snapshots.

Each trial is a fresh subprocess with an exactly pinned native. The full teacher
schedule measures step(200) and optional final-interval body-filtered readout.
A separate short schedule measures step(1)/read-every-tick diagnostic cost. Exact
recorded frame states and returned-depth/state digests gate every timing result.
This is native-only wall time, not policy/training throughput or a speed claim.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import mujoco as mj
import legophys._native as native
from legophys.mjcf_scene import load

from audit_support_force import digest, physical


OLD_NATIVE = 'a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177'
NEW_NATIVE = 'cb762ba024264b83b0f49907a7b77d0aa140c0bf6c799a1a9da3032396e988a8'
PRELEDGER_NATIVE = 'b362607952f93aa1284eb8f4bc3b5241e953da2b8a3388ee5f480a4478fc332c'


def worker(root, mode, frames_limit, batch):
    native_sha = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    expected = {'original': OLD_NATIVE, 'preledger': PRELEDGER_NATIVE}.get(mode, NEW_NATIVE)
    assert native_sha == expected
    episode = json.loads((root/'episode-teacher.json').read_text())
    frames = [json.loads(v) for v in (root/'full-actual-frames.jsonl').read_text().splitlines()][:frames_limit]
    assert len(frames) == frames_limit
    initial = episode['initial_state']
    q = initial['joint_positions_rad'] + sum(initial['body_poses_xyz_wxyz'], [])
    assert hashlib.sha256((root/'model.xml').read_bytes()).hexdigest() == episode['scene']['xml_sha256']
    step_seconds = read_seconds = 0.
    read_calls = ticks = 0
    signatures, read_pair_counts = [], []
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        start = perf_counter()
        world, _, _, _ = load(root/'model.xml', Path(episode['scene']['assets'][0]['path']).parent, q)
        load_seconds = perf_counter()-start
        assert physical(world) == initial
        if mode not in ('original', 'preledger'):
            world.configure_impulse_ledger(mode in ('capture', 'read'))
        previous = initial
        for frame in frames:
            assert physical(world) == previous == frame['pre']
            world.control(frame['action']['joint_targets_rad'])
            count = len(frame['diagnostics']['tick_evidence'])
            assert count % batch == 0
            peak = 0.
            for _ in range(count//batch):
                start = perf_counter()
                depth = world.step(batch)
                step_seconds += perf_counter()-start
                peak = max(peak, depth)
                ticks += batch
                if mode == 'read':
                    start = perf_counter()
                    view = world.impulse_ledger(1)
                    read_seconds += perf_counter()-start
                    read_calls += 1
                    last = view['last_native_interval']
                    assert (last['pre_tick'], last['post_tick']) == (world.tick-1, world.tick)
                    assert last['body_velocity_impulses_complete']
                    assert last['arm_rows_registered'] == last['arm_rows_final_recorded']
                    assert not last['dropped_records'] and not last['arm_metadata_misses']
                    read_pair_counts.append(len(last['pairs']))
            previous = physical(world)
            assert previous == frame['post']
            signatures.append((previous, peak, world.contacts(), world.arm_contacts(),
                               world.support_impulses(1), world.jaw_loads(1), world.jaw_balance()))
    return dict(mode=mode, batch=batch, frames=len(frames), ticks=ticks,
                native_sha256=native_sha, state_depth_contact_digest=digest(signatures),
                load_seconds=load_seconds, native_step_seconds=step_seconds,
                ledger_read_seconds=read_seconds, step_plus_read_seconds=step_seconds+read_seconds,
                ledger_read_calls=read_calls,
                sampled_pair_count_max=max(read_pair_counts, default=0),
                sampled_pair_count_sum=sum(read_pair_counts),
                foreign_snapshot_input=False, mj_step_forbidden=True,
                all_recorded_frame_states_exact=True)


def run(root, old_python, preledger_python, new_python, repeats, output):
    assert repeats >= 3, 'at least three interleaved fresh trials per mode'
    modes = ('original', 'preledger', 'off', 'capture', 'read')
    schedules = [('full_batch200', 163, 200), ('prefix1200_native1', 6, 1)]
    records, summaries = [], {}
    rng = random.Random(2026)
    for schedule, frames, batch in schedules:
        trials = []
        for repeat in range(repeats):
            order = list(modes)
            rng.shuffle(order)
            for mode in order:
                python = {'original': old_python, 'preledger': preledger_python}.get(mode, new_python)
                command = [str(python), str(Path(__file__).resolve()), '--worker',
                           '--teacher-root', str(root), '--mode', mode,
                           '--frames', str(frames), '--batch', str(batch)]
                env = dict(os.environ)
                # No profiling counters are enabled for a timing comparison.
                assert not any(k.startswith('LEGOPHYS_') and v not in ('', '0') for k, v in env.items())
                process = subprocess.run(command, env=env, text=True, capture_output=True, timeout=600)
                if process.returncode:
                    raise RuntimeError(f'{command}: {process.stdout}\n{process.stderr}')
                result = json.loads(process.stdout)
                result.update(schedule=schedule, repeat=repeat, execution_order=len(records))
                records.append(result)
                trials.append(result)
                print(json.dumps({k:result[k] for k in ('schedule', 'mode', 'repeat', 'ticks',
                    'native_step_seconds', 'ledger_read_seconds', 'state_depth_contact_digest')}), flush=True)
        assert len({v['state_depth_contact_digest'] for v in trials}) == 1
        summary = {}
        for mode in modes:
            population = [v for v in trials if v['mode'] == mode]
            entry = dict(repeats=len(population), ticks_per_trial=population[0]['ticks'])
            for field in ('native_step_seconds', 'ledger_read_seconds', 'step_plus_read_seconds'):
                values = [v[field] for v in population]
                entry[field] = dict(min=min(values), median=statistics.median(values), max=max(values))
            summary[mode] = entry
        original = summary['original']['step_plus_read_seconds']['median']
        preledger = summary['preledger']['step_plus_read_seconds']['median']
        off = summary['off']['step_plus_read_seconds']['median']
        for mode in modes:
            median = summary[mode]['step_plus_read_seconds']['median']
            summary[mode]['median_ratio_to_original'] = median/original
            summary[mode]['median_ratio_to_preledger'] = median/preledger
            summary[mode]['median_ratio_to_new_off'] = median/off
        summaries[schedule] = summary
    report = dict(kind='fresh native-only observational ledger overhead; no training throughput claim',
                  platform=f'{platform.system()} {platform.machine()} CPython {platform.python_version()}',
                  logical_cpus=os.cpu_count(), interleaved_order_seed=2026,
                  teacher_root=str(root), baseline_native_sha256=OLD_NATIVE,
                  preledger_native_sha256=PRELEDGER_NATIVE,
                  new_native_sha256=NEW_NATIVE, repeats_per_mode=repeats,
                  construction_and_assertion_time_excluded=True,
                  no_foreign_snapshots=True, solver_or_settings_changes=False,
                  ledger_read_scope='body1 final native interval only, not a 200-tick aggregate',
                  scope='wall time in this container; CPU scheduling/noise unisolated; separate subprocess per trial; native step and getter calls timed; Python assertions, inspection and object teardown outside those calls excluded',
                  summaries=summaries, trials=records)
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(summaries, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher-root', type=Path, required=True)
    parser.add_argument('--old-python', type=Path)
    parser.add_argument('--new-python', type=Path)
    parser.add_argument('--preledger-python', type=Path)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--mode', choices=('original', 'preledger', 'off', 'capture', 'read'), help=argparse.SUPPRESS)
    parser.add_argument('--frames', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--batch', type=int, choices=(1, 200), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.teacher_root, args.mode, args.frames, args.batch)))
    else:
        if not (args.old_python and args.preledger_python and args.new_python and args.output):
            parser.error('--old-python, --preledger-python, --new-python and --output are required')
        run(args.teacher_root, args.old_python, args.preledger_python, args.new_python, args.repeats, args.output)
