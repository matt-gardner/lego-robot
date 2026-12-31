"""What the training page shows about training on recordings (SFT): the latest run's log, from where that run began.

A run that continues an earlier one carries the earlier steps in its log. Only its own steps are shown, counted from 0.
"""
import json
from pathlib import Path
import threading
import time

from so101.rl_cycles_dashboard import newest_rl
from so101.rl_training_dashboard import STALE_S, _finite, _read

TRAINING = {'action': 'action_loss', 'box': 'box_loss', 'extra_action': 'corrections_action_loss', 'extra_box': 'corrections_box_loss', 'gradient': 'gradient_norm', 'seconds': 'step_seconds'}
_CACHE, _LOCK = {}, threading.Lock()


def _option(arguments, name):
    """The last value of a command line option, as argparse takes it."""
    found = [arguments[i + 1] for i, part in enumerate(arguments[:-1]) if part == name]
    return found[-1] if found else None


def _candidates(root, now):
    for run in root.glob('*'):
        if run.is_symlink() or not (run / 'sync_status.json').is_file():
            continue
        log = next((path for path in (run / 'training/sft_training.json', run / 'sft_training.json') if path.is_file()), None)
        if log is None:
            continue
        status = _read(run / 'sync_status.json', {})
        stamp = status.get('heartbeat') or status.get('observed_at') or 0
        yield status.get('state') == 'running' and now - stamp <= STALE_S, stamp, run.name, log, status


def _short(value):
    return float(f'{value:.5g}') if isinstance(value, float) else value


def _test(row):
    """One validation: error on recordings per command, and how far plans follow the told target."""
    degrees, target = row.get('action_error') or {}, row.get('same_state') or {}
    commands = degrees.get('by_command') or {}
    apart = {name.removeprefix('command '): value['separation'][-1] for name, value in target.items() if name.startswith('command ') and value.get('separation')}
    return dict(degrees=degrees.get('arm_degrees'), degrees_by={name: value.get('arm_degrees') for name, value in commands.items()}, windows=row.get('n_windows'),
                follows=(target.get('separation') or [None])[-1], follows_by=apart, states=target.get('states'))


def _read_log(path, first):
    """The parts of a log that the page needs. A log has tens of megabytes, so each version is read once."""
    key, version = str(path), (path.stat().st_mtime_ns, first)
    with _LOCK:
        if _CACHE.get(key, (None,))[0] == version:
            return _CACHE[key][1]
        log = json.loads(path.read_text())
        steps = [dict(step=row['step'] - first, **{name: _short(row.get(field)) for name, field in TRAINING.items()}) for row in log.get('steps', []) if row['step'] > first]
        tests = {}
        for row in log.get('validation', []):
            if row.get('step', -1) >= first and row.get('action_error'):
                tests[row['step'] - first] = dict(tests.get(row['step'] - first, {}), **{name: value for name, value in _test(row).items() if value not in (None, {})})
        last = log['steps'][-1] if log.get('steps') else {}
        config = log.get('run_config', {})
        found = dict(steps=steps, tests=[dict(step=step, **tests[step]) for step in sorted(tests)], status=log.get('status'), planned=config.get('steps'), batch=config.get('batch_size'),
                     extra_batch=config.get('corrections_batch') or 0, learning_rate=last.get('learning_rate'), memory_bytes=last.get('peak_memory_bytes'))
        _CACHE.clear()  # One run is watched at a time.
        _CACHE[key] = version, found
        return found


def sft_training(root: Path):
    now = time.time()
    newest = max(_candidates(root, now), key=lambda row: row[:3], default=None)
    if newest is None:
        return {'run': None}
    active, stamp, name, path, status = newest
    arguments = [str(part) for part in _read(root / name / 'prepared.json', {}).get('argv', [])]
    first, stop = int(_option(arguments, '--validation-from') or 0), _option(arguments, '--stop-at')
    try:
        log = _read_log(path, first)
    except (OSError, ValueError):
        return dict(run=name, state='log cannot be read', active=False, heartbeat=stamp, latest=False)
    other = newest_rl(root, now)
    if active:
        state = 'testing' if log['status'] == 'evaluating' else 'training' if log['steps'] else 'loading'
    else:
        state = 'finished' if status.get('state') == 'completed' else 'no sign of life' if status.get('state') == 'running' else status.get('state', 'unknown')
    return _finite(dict({key: value for key, value in log.items() if key not in ('status', 'planned')}, run=name, state=state, active=active, heartbeat=stamp, first=first,
                        total=int(stop or log['planned'] or 0) - first, error=status.get('error'), started=status.get('elapsed_seconds') and stamp - status['elapsed_seconds'],
                        latest=other is None or (active, stamp) >= other[:2]))
