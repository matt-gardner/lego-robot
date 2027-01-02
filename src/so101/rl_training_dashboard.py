"""What the reinforcement learning page shows: finished rounds from the trainer's log, the round under way from its episode server.

A round, ``update`` in the logs, is one learning step: groups of attempts from the same start, then a change of the
weights. The episode server writes every attempt down as it ends, so a round can be watched while it is played.
"""
import json
import math
from pathlib import Path, PurePosixPath
import re
import threading
import time

STALE_S = 90  # The launcher renews its heartbeat every 20 seconds.
REST_S = .534  # Seconds of a recording until the arm sets out. A try that begins there is from rest.
STAGES = {'never touched the piece': 'missed', 'touched the piece': 'touched', 'lifted the piece': 'lifted', 'succeeded': 'succeeded'}
_PRACTICE = re.compile(r'u(\d+)-(\d+)-(\d+)-(\d+)\Z')
_TEST = re.compile(r'v(\d+)-(\d+)-\d+-\d+\Z')
_FOLDER = re.compile(r'[A-Za-z0-9_.-]+\Z')


def _read(path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _lines(path):
    """Rows of a log that is being written; a last line cut short is left out."""
    try:
        text = path.read_text()
    except OSError:
        return []
    rows = []
    for line in text.splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def _finite(value):
    """Browsers cannot read the Infinity and NaN that Python writes."""
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _assistance(late):
    """Share of the recorded motion that is already done when the model takes over. ``late``: the server's account of a start."""
    done, left = late.get('time_s'), late.get('remaining_s')
    if not all(isinstance(value, (int, float)) for value in (done, left)):
        return None
    done = max(0., done - REST_S)
    return done / (done + left) if done + left > 0 else None


class EpisodeLogs:
    """Attempts from the logs of episode servers. Only what was added since the last look is read."""

    def __init__(self):
        self.files, self.lock = {}, threading.Lock()

    def attempts(self, folder):
        with self.lock:
            return [row for path in sorted(folder.glob('episodes-*.jsonl')) for row in self._file(path)]

    def _file(self, path):
        done, rows = self.files.get(path, (0, []))
        try:
            size = path.stat().st_size
            if size < done:
                done, rows = 0, []
            if size > done:
                with path.open('rb') as file:
                    file.seek(done)
                    new = file.read()
                new = new[:new.rfind(b'\n') + 1]
                rows = rows + [row for line in new.splitlines() if (row := self._attempt(line))]
                self.files[path] = done + len(new), rows
        except OSError:
            pass  # The shared folder hesitated; the next look catches up.
        return rows

    @staticmethod
    def _attempt(line):
        try:
            row = json.loads(line)
            name, late = row['episode'], row.get('late_start') or {}
        except (ValueError, KeyError, TypeError):
            return None
        found = dict(success=row.get('success'), stage=STAGES.get(row.get('furthest'), 'error') if row.get('success') is not None else 'error')
        if match := _PRACTICE.match(name):
            update, group, each, began = map(int, match.groups())
            whole = late.get('phase') != 'close' and not late.get('offset_s')
            return dict(found, kind='practice', update=update, group=group, each=each, began=began, before_s=None if whole else -late.get('offset_s', 0.),
                        start=row.get('start'), assistance=_assistance(late), held=late.get('phase') in ('transport', 'place'), beside=any(late.get('joint_offset') or ()))
        if match := _TEST.match(name):
            return dict(found, kind='test', update=int(match[1]), began=int(match[2]))
        return None


LOGS = EpisodeLogs()


def _is_rl(run):
    """A paused run has its launch file in a ``launcher-N`` folder, where each restart puts the one before."""
    return any('train_rl.py' in str(part) for path in (run / 'prepared.json', *run.glob('launcher-*/prepared.json')) for part in _read(path, {}).get('argv', []))


def _newest(root, now):
    found = []
    for run in root.glob('*'):
        if run.is_symlink() or not (run / 'sync_status.json').is_file() or not _is_rl(run):
            continue
        status = _read(run / 'sync_status.json', {})
        stamp = status.get('heartbeat') or status.get('observed_at') or 0
        found.append((status.get('state') == 'running' and now - stamp <= STALE_S, stamp, run.name, run, status))
    return max(found, key=lambda row: row[:3], default=None)


def _latest(attempts):
    """A round that was cut off and played again after a restart counts only once."""
    newest = {}
    for row in attempts:
        key = row['kind'], row['update']
        newest[key] = max(newest.get(key, 0), row['began'])
    return [row for row in attempts if row['began'] == newest[row['kind'], row['update']]]


def _verdicts(attempts):
    """Starting positions where every attempt failed, where outcomes differed, and where every attempt succeeded."""
    groups, counts = {}, dict(too_hard=0, mixed=0, all_pass=0)
    for row in attempts:
        if row['success'] is not None:
            groups.setdefault(row['group'], []).append(bool(row['success']))
    for outcomes in groups.values():
        counts['all_pass' if all(outcomes) else 'mixed' if any(outcomes) else 'too_hard'] += 1
    return counts if groups else None


def _step(row, before, attempts):
    stages = {stage: 0 for stage in (*STAGES.values(), 'error')}
    for attempt in attempts:
        stages[attempt['stage']] += 1
    memory = row.get('least_available_gb')
    memory = [value for value in memory.values() if isinstance(value, (int, float))] if isinstance(memory, dict) else [memory] if memory else []
    return dict(update=row['update'], successes=row.get('successes') or {}, before_s=next(iter((row.get('fronts') or {}).values()), None),
                groups=row.get('groups'), mixed=row.get('mixed'), stages=stages if attempts else None, verdicts=_verdicts(attempts), change=row.get('change_mean'),
                learning_rate=row.get('learning_rate'), applied=row.get('applied'), undone=row.get('undone'), tries=len(row.get('tried') or ()),
                why=row.get('why'), seconds=row['learned_s'] - before, play_s=row.get('collect_s'), learn_s=row.get('learn_s'),
                attempts_an_hour=row.get('episodes_an_hour'), least_memory_gb=min(memory, default=None), memory_errors=row.get('memory_errors'))


def rl_training(root: Path, logs=LOGS):
    now = time.time()
    newest = _newest(root, now)
    if newest is None:
        return {'run': None}
    active, stamp, _, run, status = newest
    log, tests = _lines(run / 'training/log.jsonl'), _lines(run / 'training/evaluations.jsonl')
    starts, ends = [row for row in log if 'started' in row], [row for row in log if 'ended' in row]
    arguments = starts[-1].get('arguments', {}) if starts else {}
    exchange = root.resolve().parent / 'data/collection-logs/episode-tests'

    def played(option):
        names = dict.fromkeys(PurePosixPath(str(row.get('arguments', {}).get(option))).name for row in starts)
        return [row for name in names if name != 'None' and _FOLDER.match(name) for row in logs.attempts(exchange / name)]

    practice, testing = _latest([row for row in played('server') if row['kind'] == 'practice']), _latest([row for row in played('eval_server') if row['kind'] == 'test'])
    by_round = {}
    for row in practice:
        by_round.setdefault(row['update'], []).append(row)
    steps, before = {}, 0.
    for row in log:
        if 'learned_s' in row and 'update' in row:
            steps[row['update']] = _step(row, before, by_round.get(row['update'], []))
            before = row['learned_s']
    steps = [steps[update] for update in sorted(steps)]
    tests = [tests_row for _, tests_row in sorted({row['update']: row for row in tests}.items())]
    results = [dict(update=row['update'], counts=row.get('counts') or {}, regular_error=row.get('sft_error')) for row in tests]
    done = steps[-1]['update'] if steps else 0
    groups, each = (int(arguments.get(name, 0) or 0) for name in ('groups', 'each'))
    current = [row for row in by_round.get(done + 1, [])]
    tested = {row['update'] for row in results}
    under_test = [row for row in testing if row['update'] not in tested]
    every = int(arguments.get('evaluate_every', 0) or 0)
    if not active:
        state = 'finished' if status.get('state') == 'completed' else 'no sign of life' if status.get('state') == 'running' else status.get('state', 'unknown')
    elif not starts:
        state = 'loading'
    elif ends and log[-1] is ends[-1]:
        state = 'finished'
    elif not tested or every and done and done % every == 0 and done not in tested:
        state = 'testing'
    elif not current:
        state = 'preparing'
    else:
        state = 'practising' if len(current) < groups * each else 'learning'
    return _finite(dict(
        run=run.name, state=state, active=active, heartbeat=stamp, started=status.get('elapsed_seconds') and stamp - status['elapsed_seconds'],
        ended=ends[-1].get('why') if ends and log[-1] is ends[-1] else status.get('error'), command=arguments.get('command'),
        rounds=int(arguments.get('updates', 0) or 0), groups=groups, each=each, test_every=every, most_change=float(arguments.get('most_change', 0) or 0),
        most_error=float(arguments.get('most_error', 0) or 0), first_before_s=float(arguments.get('front', 0) or 0), steps=steps, tests=results,
        now=dict(round=done + 1, attempts=[{key: row[key] for key in ('group', 'each', 'success', 'stage', 'before_s', 'beside')} for row in current]) if active else None,
        testing=dict(done=len(under_test), successes=sum(bool(row['success']) for row in under_test),
                     total=sum(row['episodes'] + row.get('errors', 0) for row in results[0]['counts'].values()) if results else None) if state == 'testing' else None))
