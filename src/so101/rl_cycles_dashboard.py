"""What the reinforcement learning page shows about runs that take turns between trying and planner lessons.

Every round has three parts: groups of tries from the same start, one step that learns from them, and a few steps on planner
examples. The trainer keeps ``log.jsonl`` with one row per finished round, ``attempts/attempts.jsonl`` with every try and
``evaluations.jsonl`` with the tests, all in its own folder. The round under way is read from the episode servers.
Runs of the older trainer are shown by :mod:`so101.rl_training_dashboard`.
"""
import json
import math
from pathlib import Path
import re
import time

from so101.rl_training_dashboard import LOGS, REST_S, STAGES, EpisodeLogs, _assistance, _finite, _latest, _lines, _newest, _read, rl_training

SILENT_S = 2700  # Learning from every decision of a round writes nothing for about 25 minutes.
SIZES = (('under 40', 0, 40), ('40 to 79', 40, 80), ('80 and more', 80, 10 ** 9))
KINDS = {'all failed': 'too_hard', 'mixed': 'mixed', 'all succeeded': 'all_pass'}
LOSSES = ('action', 'mask', 'box', 'depth')
CATEGORIES = ('place ordinary', 'place piece far', 'place goal far', 'grasp', 'push', 'view')  # As the trainer names them; each has a starting point of its own.
_NAME = re.compile(r'u(\d+)-(\d+)-(\d+)-(\d+)\Z')
_COUNT = re.compile(r'(\d+) of (\d+)\Z')


class RunAttempts(EpisodeLogs):
    """The tries of finished rounds, which the trainer writes down with the command and the size of the pile."""

    def of(self, path):
        with self.lock:
            return self._file(path)

    @staticmethod
    def _attempt(line):
        try:
            row = json.loads(line)
            update, group, each, began = map(int, _NAME.match(row['attempt']).groups())
            outcome = row.get('outcome') or {}
        except (ValueError, KeyError, TypeError, AttributeError):
            return None
        return dict(kind='practice', update=update, group=group, each=each, began=began, success=row.get('success'), start=row.get('start'), command=row.get('command'), pieces=row.get('pieces'), category=_category(row), assistance=_assistance(started := outcome.get('late_start') or {}), motion_s=_motion(started),
                    whole=row.get('kind') == 'whole', before=row.get('before_s'), late=row.get('late') or {}, seconds=outcome.get('episode_s'), stage=STAGES.get(outcome.get('furthest'), 'error') if row.get('success') is not None else 'error')


FINISHED = RunAttempts()


def _category(row):
    """The kind of task, by the same distances as the trainer: the piece 28 cm or more from the robot, else the goal 27 cm or more."""
    if row.get('command') != 'place':
        return row.get('command')
    return 'place piece far' if (row.get('piece_mm') or 0) >= 280 else 'place goal far' if (row.get('goal_mm') or 0) >= 270 else 'place ordinary'


def _motion(late):
    """Seconds of the recorded motion, from setting out to its end."""
    done, left = late.get('time_s'), late.get('remaining_s')
    return done + left - REST_S if isinstance(done, (int, float)) and isinstance(left, (int, float)) else None


def _categories(attempts):
    """For each kind of task in a round: how many of its tries worked."""
    return {name: count for name in CATEGORIES if (count := _shares([row for row in attempts if row['category'] == name]))}


def _share_done(name, start, finished):
    """The share of the motion that is done for a kind of task at a setting. The trainer tells settings in seconds before the grip; the share is the average over that kind's tries from rest, which know both times."""
    if start == 'rest':
        return 0.
    shares = [max(0., row['before'] - start) / row['motion_s'] for row in finished if row['category'] == name and row['whole'] and row['motion_s'] and isinstance(row['before'], (int, float))]
    return sum(shares) / len(shares) if shares else None


def _settings(row, finished):
    """The assistance each kind of task was set to while a round was played. The trainer writes the settings down after the round, when some may just have moved."""
    tasks = row.get('tasks') or {}
    moved = {name: text.split(' -> ')[0] for name, text in (tasks.get('moved') or {}).items()}
    played = {name: moved.get(name, now) for name, (now, *_) in (tasks.get('level') or {}).items()}
    return {name: _share_done(name, start if start == 'rest' else float(start), finished) for name, start in played.items() if name in CATEGORIES}


def _levels(rows, finished):
    """Where each kind of task starts now."""
    newest = next((row['tasks']['level'] for row in reversed(rows) if (row.get('tasks') or {}).get('level')), None)
    if not newest:
        return None
    found = []
    for name in CATEGORIES:
        if name not in newest:
            continue
        start, won, tries = newest[name]
        moves = [dict(update=row['update'], text=row['tasks']['moved'][name]) for row in rows if name in ((row.get('tasks') or {}).get('moved') or {}) and (row.get('tasks') or {}).get('level')]
        found.append(dict(name=name, start=None if start == 'rest' else start, assistance=_share_done(name, start, finished), won=won, tries=tries, moved=moves[-1] if moves else None))
    return found


def _count(text):
    found = _COUNT.match(text) if isinstance(text, str) else None
    return [int(found[1]), int(found[2])] if found else None


def _shares(rows):
    judged = [row for row in rows if row['success'] is not None]
    return [sum(bool(row['success']) for row in judged), len(judged)] if judged else None


def _times(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.


def newest_cycles(root, now):
    """(alive, last sign of life, name, folder) of the run that wrote last, or None.

    Runs can share a play server, so its files say that the newest run is alive, but not which run is the newest."""
    found = []
    for run in (*root.glob('rl-*'), *root.glob('grpo-*')):
        if run.is_symlink() or not (run / 'attempts').is_dir():
            continue
        written = max(map(_times, (run / 'log.jsonl', run / 'attempts/attempts.jsonl', run / 'evaluations.jsonl')))
        found.append((written or _times(run / 'attempts'), run.name, run))
    if not found:
        return None
    written, name, run = max(found, key=lambda row: row[:2])
    stamp = max([written, _times(run), *(_times(path) for folder in _servers(root, _began(run)) for path in (folder, *folder.glob('episodes-*.jsonl')))])
    return now - stamp <= SILENT_S, stamp, name, run


def _began(run):
    """When the first round began. Older runs used the same names for their tries, so the time tells them apart."""
    rows = FINISHED.of(run / 'attempts/attempts.jsonl')
    return min((row['began'] for row in rows), default=_times(run / 'attempts')) - 60


def _servers(root, began):
    exchange = root.resolve().parent / 'data/collection-logs/episode-tests'
    return [folder for folder in sorted({*exchange.glob('rl-*-train'), *exchange.glob('rl-*-rc*')}) if max(map(_times, (folder, *folder.glob('episodes-*.jsonl')))) >= began]


def _losses(row, source):
    row = row.get(source) or {}
    return {part: {name: row.get(f'{part} {name}') for name in LOSSES} for part in ('ordinary', 'corrections')}


def _way(attempt, lengths):
    """How much of the way a try does itself: 0 at the hard part (closing the gripper for a grasp), 1 from the beginning. None if unknown.

    Starts are called ``<task>`` as first listed, or ``<task>_<distance>``, where ``rest`` is the beginning of the recording."""
    task, _, distance = str(attempt['start']).partition('_')
    if attempt['whole'] or distance == 'rest':
        return 1.
    before, length = attempt['before'], lengths.get(task)
    if before is None and attempt['command'] == 'grasp':  # Rounds without the distance: it is only certain for grasps.
        before = -attempt['late'].get('offset_s', math.nan)
    if not isinstance(before, (int, float)) or not math.isfinite(before) or not isinstance(length, (int, float)) or length < .1:
        return None
    return min(1., max(0., before / length))


def _lengths(run):
    """Seconds from setting out until the hard part, by the name of the task."""
    try:
        found = json.loads((run / 'rest-seconds.json').read_text())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _distances(attempts, lengths):
    ways = [(attempt, _way(attempt, lengths)) for attempt in attempts]
    known = [(attempt, way) for attempt, way in ways if way is not None]
    groups = {'all': known, **{name: [(attempt, way) for attempt, way in known if attempt['pieces'] is not None and low <= attempt['pieces'] < high] for name, low, high in SIZES}}
    return dict(way={name: sum(way for _, way in rows) / len(rows) for name, rows in groups.items() if rows},
                by_start={name: count for name, rows in (('rest', [attempt for attempt, way in ways if way is not None and way >= .95]), ('later', [attempt for attempt, way in ways if way is None or way < .95])) if (count := _shares(rows))})


def _step(row, attempts, lengths, finished):
    stages = {stage: 0 for stage in (*STAGES.values(), 'error')}
    for attempt in attempts:
        stages[attempt['stage']] += 1
    play, burst = row.get('play_s') or {}, row.get('burst') or {}
    success = {name: count for name, text in (row.get('success') or {}).items() if name != 'all' and (count := _count(text))}
    sizes = {name: count for name, low, high in SIZES if (count := _shares([attempt for attempt in attempts if attempt['pieces'] is not None and low <= attempt['pieces'] < high]))}
    parts = dict(deciding=play.get('deciding'), waiting=play.get('waiting_for_pictures_or_physics'), learning=row.get('learn_s'), lessons=burst.get('took_s'))
    known = [value for value in parts.values() if isinstance(value, (int, float))]
    parts['rest'] = max(0., row['update_s'] - sum(known)) if isinstance(row.get('update_s'), (int, float)) else None
    kinds = row.get('kinds') or {}
    return dict(update=row['update'], at=row.get('at'), successes=success, sizes=sizes, **_distances(attempts, lengths), assistance=_settings(row, finished), categories=_categories(attempts), groups=row.get('groups'), mixed=row.get('mixed'), stages=stages if attempts else None,
                verdicts={KINDS[name]: kinds.get(name, 0) for name in KINDS} if kinds else None, change=row.get('change_mean'), outside=row.get('ratio_outside_clip'), learning_rate=row.get('learning_rate'),
                applied=bool(row.get('applied')) and not row.get('taken_back'), undone=row.get('undone'), why='taken back' if row.get('taken_back') else None, tries=1, seconds=row.get('update_s'), play_s=row.get('collect_s'), learn_s=row.get('learn_s'), parts=parts,
                attempts_an_hour=row.get('attempts_an_hour'), batch=row.get('mean_batch'), gpu_play=row.get('gpu_busy_in_play'), gpu_learn=row.get('gpu_busy_in_learning'),
                success_s=row.get('seconds_of_successes'), wobble=row.get('wobble_deg'), lessons=burst.get('steps') or 0, losses=_losses(row, 'burst'), memory_gb=row.get('graphics_gb'), swap_gb=row.get('swap_gb'),
                memory_errors=row.get('memory_errors'))


def _tests(rows):
    """The fixed tests by round. ``seconds``: each kind's mean time of a success. ``paired``: the times of the tries that worked both in the first test and in this one, by start and seed; harder tasks that newly work do not make these longer."""
    found = {}
    for row in rows:
        if 'update' in row:
            counts = row.get('counts') or {}
            found[row['update']] = dict(update=row['update'], counts=counts, regular_error=row.get('sft_error'), seconds={kind: count['success_s'] for kind, count in counts.items() if count.get('success_s') is not None}, tries=row.get('tries') or {})
    found = [found[update] for update in sorted(found)]
    def timed(row):
        return {seed: seconds for seed, won, seconds in zip(row.get('seeds') or range(len(row['won'])), row['won'], row['seconds']) if won and seconds is not None}
    first = {start: timed(row) for start, row in found[0]['tries'].items()} if found else {}
    for test in found:
        both = [(first[start][seed], now) for start, row in test['tries'].items() if start in first for seed, now in timed(row).items() if seed in first[start]]
        test['paired'] = dict(tries=len(both), before=sum(before for before, _ in both) / len(both), now=sum(now for _, now in both) / len(both)) if both and test is not found[0] else None
    return [{key: value for key, value in test.items() if key != 'tries'} for test in found]


def cycles(root, newest, logs=LOGS):
    active, stamp, _, run = newest
    began, finished = _began(run), _latest(FINISHED.of(run / 'attempts/attempts.jsonl'))
    by_round = {}
    for row in finished:
        by_round.setdefault(row['update'], []).append(row)
    lengths = _lengths(run)
    rows = [row for row in _lines(run / 'log.jsonl') if isinstance(row.get('update'), int)]
    steps = {row['update']: _step(row, by_round.get(row['update'], []), lengths, finished) for row in rows}
    steps = [steps[update] for update in sorted(steps)]
    tests = _tests(_lines(run / 'evaluations.jsonl'))
    done, groups = steps[-1]['update'] if steps else 0, next((step['groups'] for step in reversed(steps) if step['groups']), 16)
    total = sum(map(len, (rows for update, rows in by_round.items() if update == done))) or 8 * groups
    each = max(1, round(total / groups))
    live = _latest([row for folder in _servers(root, began) for row in logs.attempts(folder) if row['kind'] == 'practice' and row['began'] >= began and row['update'] == done + 1])
    tasks = {row['start']: dict(command=row['command'], pieces=row['pieces'], category=row['category']) for row in FINISHED.of(run / 'attempts/attempts.jsonl')}
    playing = _read(run / 'now.json', {})  # The trainer's list of this round's starts, by number.
    told = {int(number): dict(command=start.get('command'), pieces=start.get('pieces'), category=start.get('kind')) for number, start in playing.get('starts', {}).items()} if playing.get('update') == done + 1 else {}
    groups = len(told) or groups  # A round may have more starts than the one before.
    state = 'no sign of life' if not active else 'preparing' if not live else 'practising' if len(live) < groups * each else 'learning'
    return _finite(dict(
        run=run.name, style='cycles', state=state, active=active, heartbeat=stamp, started=began + 60, ended=None, command=None, rounds=0, groups=groups, each=each, test_every=25 if run.name.startswith('grpo-') else 10, most_change=.5, most_error=0,
        first_before_s=0, levels=_levels(rows, finished), steps=steps, tests=tests, testing=None,
        now=dict(round=done + 1, attempts=[dict({key: row[key] for key in ('group', 'each', 'success', 'stage', 'before_s', 'beside', 'held', 'assistance')}, **({'before_s': None} if str(row['start']).endswith('_rest') else {}), **(told.get(row['group']) or tasks.get(row['start'], {}))) for row in live]) if active else None))


def newest_rl(root, now):
    """(alive, last sign of life) of the newest run of either trainer, or None."""
    return max([row[:2] for row in (_newest(root, now), newest_cycles(root, now)) if row], default=None)


def rl_page(root: Path):
    now = time.time()
    older, newest = _newest(root, now), newest_cycles(root, now)
    return cycles(root, newest) if newest and (older is None or newest[:2] >= older[:2]) else rl_training(root)
