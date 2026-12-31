"""Matt's plays in the standing worker: job files of his plays (work/matt-queue/ID.json, from the coordinator) come before everything else. Used by loop_worker.py.

{play, moments, kinds, use: "train" | "test", pile, target, ...}. With "train" the planner answers from the named moments of the play itself (play_answers.py) and those are lessons; with "test" nothing of that pile is ever taught.
Either way ``LIKE_WANTED`` standing hands like those of his failures are made in other piles (stand_mass.py --like), one a piece, at most two a pile. Then ID.grasp.json names all that was handed over, and what kinds nothing was made for.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

QUEUE = Path('/mnt/data/lego-planner-takeover/work/matt-queue')
KINDS = {'closes too high': 'too high', 'closes beside the piece': 'far beside', 'beside': 'far beside', 'too high': 'too high'}
LIKE_WANTED, MOST_PILES, OWN_S = 45, 90, 900


def test_piles():
    path = QUEUE / 'test-piles.txt'
    return set(path.read_text().split()) if path.exists() else set()


class Plays:
    """The open job files and how far each is."""

    def __init__(self, made):
        self.made, self.open = made, {}

    def look(self):
        for path in sorted(QUEUE.glob('*.json')):
            name = path.stem
            if name.endswith('.grasp') or '.' in name or name in self.open or (QUEUE / f'{name}.grasp.json').exists():
                continue
            try:
                doc = json.loads(path.read_text())
                known = [KINDS[kind] for kind in doc['kinds'] if kind in KINDS]
            except (ValueError, KeyError):  # Still being written.
                continue
            own = [second for second in doc.get('moments', ()) if second > 0] if doc.get('use') == 'train' and doc['command'] in ('grasp', 'place') else []
            self.open[name] = dict(doc=doc, like=list(dict.fromkeys(known)), without=[kind for kind in doc['kinds'] if kind not in KINDS], own=own, asked_own=not own, piles=0, running=0, given=Counter(), names=dict(own=[], like=[]), left=Counter())
            if not own and not known:  # Nothing for this worker.
                self.open[name]['running'] = 1
                self.back('like', name, [], {})

    def next(self, piles):
        """``(what, play, more)`` of the next job, or None. ``piles``: allowed ones, any order."""
        for name, row in self.open.items():
            if not row['asked_own']:
                row['asked_own'] = True
                row['running'] += 1
                return 'matt', name, row['own']
            if row['like'] and row['given']['like'] + row['running'] < LIKE_WANTED and row['piles'] < MOST_PILES:
                order = sorted((pile for pile in piles if pile != row['doc']['pile']), key=lambda pile: hashlib.sha256(f'{name} {pile}'.encode()).hexdigest())
                if row['piles'] < len(order):
                    row['piles'] += 1
                    row['running'] += 1
                    return 'like', name, order[row['piles'] - 1]
        return None

    def back(self, what, name, given, left):
        row = self.open[name]
        row['running'] -= 1
        part = 'own' if what == 'matt' else 'like'
        row['given'][part] += len(given)
        row['names'][part] += given
        row['left'].update(left)
        done = not row['running'] and row['asked_own'] and (not row['like'] or row['given']['like'] >= LIKE_WANTED or row['piles'] >= MOST_PILES)
        if done:
            path = QUEUE / f'{name}.grasp.json'
            text = json.dumps(dict(play=name, use=row['doc'].get('use'), at=datetime.now(timezone.utc).isoformat(timespec='seconds'), answers_from_the_play=row['names']['own'], like_cases=row['names']['like'], kinds_made=row['like'], kinds_not_made=row['without'], left_out=dict(row['left'])), indent=1)
            path.with_suffix('.partial').write_text(text)
            path.with_suffix('.partial').rename(path)
            del self.open[name]
        return done

    def waiting(self):
        """Whether there is a job to begin."""
        return any(not row['asked_own'] or row['like'] and row['given']['like'] + row['running'] < LIKE_WANTED and row['piles'] < MOST_PILES for row in self.open.values())


def own_answers(doc, moments, out):
    """Folders of the planner's answers from these seconds of the play; in a process of its own, as the run is repeated from its first tick."""
    out.mkdir(parents=True, exist_ok=True)
    data = QUEUE.parents[1] / 'data'
    for name in ('piles', 'robot', '.rust-pile-flat-index.json'):
        if not (out / name).is_symlink():
            (out / name).symlink_to(data / name)
    subprocess.run([sys.executable, str(Path(__file__).with_name('play_answers.py')), str(data), doc['play'], str(out), '--rough', '--at', *map(str, moments)], timeout=OWN_S, capture_output=True, check=True)
    return [row['saved'] for row in json.loads((out / 'answers.json').read_text()) if row.get('saved')]
