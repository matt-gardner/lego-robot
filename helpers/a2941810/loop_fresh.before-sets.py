"""The answers that arrive while the model trains (Matt, Dec 31: a tight loop). Every REFRESH seconds the new lines of planner/loop/answered*.jsonl become a small checked set (loop_publish.py) that joins the draw at once; no set is rebuilt and nothing starts anew.

In every step up to MOST of the correction windows come from them, in the places of the older own-wrong ones: a new recording first QUICK times, at least GAP steps apart, then as an ordinary one, once in about EVERY steps."""
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
import torch
from torch.utils.data import default_collate

W, L = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']) / 'loop'
number = lambda name, usual: type(usual)(os.environ.get(name, usual))


def lines_of(path):
    """Complete lines only: the last may still be being written."""
    if not path.exists():
        return []
    text = path.read_text()
    return [json.loads(line) for line in text[:text.rfind('\n') + 1].splitlines() if line.strip()]


def join(first, second):
    """Two batches as one; windows of one state keep their common noise."""
    if first.keys() != second.keys():
        raise ValueError(f'batches with other entries: {sorted(first.keys() ^ second.keys())}')
    count, found = len(first['noise_of']), {}
    for key, value in first.items():
        other = second[key] + count if key == 'noise_of' else second[key]
        if key == 'roles':  # One column a role, each with an entry a window (Dec 31 21:43Z: appended as further columns, this ended the loop at its first new answers).
            assert len(value) == len(other), 'another number of roles'
            found[key] = [list(a) + list(b) for a, b in zip(value, other)]
            continue
        found[key] = torch.cat([value, other]) if isinstance(value, torch.Tensor) else list(value) + list(other)
    many = count + len(second['noise_of'])
    wrong = [key for key, value in found.items() if any(len(column) != many for column in (value if key == 'roles' else [value]))]
    assert not wrong, ('entries of another length', wrong)
    return found


class Fresh:
    def __init__(self, sft, out, say, sources=('play', 'mass'), start=True):
        self.sft, self.file, self.say, self.sources, self.step = sft, out / 'fresh.json', say, set(sources), 0
        state = json.loads(self.file.read_text()) if self.file.exists() else {}
        self.names, self.seen, self.drawn, self.last = state.get('names', []), set(state.get('seen', [])), Counter(state.get('drawn', {})), dict(state.get('last', {}))
        self.about, self.sets, self.keys, self.gone, self.lock = state.get('about', {}), {}, {}, set(), threading.Lock()
        self.most, self.quick, self.gap, self.every = number('FRESH_MOST', 24), number('FRESH_QUICK', 5), number('FRESH_GAP', 8), number('FRESH_EVERY', 100)
        self.rng, self.over, self.error = np.random.default_rng([len(self.names), 83]), threading.Event(), None
        for name in self.names:
            self.open(name)
        self.withdraw()
        self.usual, self.draw = sft.corrections.batch, sft.corrections.windows.draw
        self.wrong = self.draw.wrong
        sft.corrections.batch = self.batch
        if start:
            threading.Thread(target=self.watch, daemon=True).start()

    # --- taking in ------------------------------------------------------------------------

    def open(self, name):
        from so101.control_model.blind_grasps import first_good_frames
        from so101.corrections import CorrectionBatches
        old = self.sft.corrections
        made = CorrectionBatches(Path(os.environ['LEGO_ROOT']) / f'data/corrections/{name}/sft', self.sft.make, seed=0, workers=old.workers, pool=old.pool)  # The renderers are shared; only the filler thread uses them.
        made.bridge.ds.blind_grasps = first_good_frames([W / f'blind-{name}/corrections.json'])
        keys = {}
        for key, (_, _, segment, _, _) in made.snapshot.data.items():
            keys.setdefault(made.snapshot.segments[segment][0]['recording_id'], []).append(key)
        with self.lock:
            self.sets[name] = made
            for rid, own in keys.items():
                self.keys[rid] = name, sorted(own, key=lambda key: int(key.rsplit(':', 1)[1]))[:60]

    def withdraw(self):
        gone = set()
        for own in ('', '-held'):
            taken = lines_of(L / f'withdrawn{own}.jsonl')
            names, kinds = {line['trajectory'] for line in taken if line.get('trajectory')}, {line['kind'] for line in taken if line.get('kind') and not line.get('trajectory')}
            gone |= {rid for rid, about in self.about.items() if about['trajectory'] in names or about['list'] == own and about.get('kind') in kinds}
        self.gone = gone

    def refresh(self):
        new = [dict(line, list=own) for own in ('', '-held') for line in lines_of(L / f'answered{own}.jsonl') if line.get('source') in self.sources and line['trajectory'] not in self.seen]
        new = list({line['trajectory']: line for line in new}.values())
        if new:
            began, name = time.time(), f'loop-live-{int(time.time())}'
            listed = W / f'{name}.json'
            listed.write_text(json.dumps(new))
            done = subprocess.run(['nice', '-n', '5', sys.executable, '-W', 'ignore', str(W / 'loop_publish.py'), name, str(listed)], capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS='1'))
            result = next((line[7:] for line in done.stdout.splitlines() if line.startswith('RESULT ')), None)
            if result is None:
                raise RuntimeError(f'{name}: {done.stderr[-500:]}')
            result, by = json.loads(result), {line['trajectory']: line for line in new}
            for trajectory, rid in result['used'].items():
                self.about[rid] = {key: by[trajectory].get(key) for key in ('trajectory', 'command', 'kind', 'source', 'from_attempt', 'made_at', 'list')} | dict(taken_at=time.time(), step=self.step)
            if result['used']:
                self.open(name)
                self.names.append(name)
            self.seen |= by.keys()
            self.save()
            self.say(f'NEW LESSONS {len(result["used"])} of {len(new)} in {time.time() - began:.0f} s, now {len(self.keys)};', dict(Counter(f"{by[t]['command']} {by[t]['source']}" for t in result['used'])), 'refused', dict(Counter(result['refused'].values())))
        self.withdraw()

    def watch(self):
        failed = 0
        while not self.over.wait(number('REFRESH', 180)):
            try:
                self.refresh()
                failed = 0
            except Exception as error:  # A bad line or set must not end the training; but it must be seen.
                failed += 1
                self.error = repr(error)[:400]
                self.say('NEW LESSONS FAILED', failed, self.error)

    def save(self):
        part = self.file.with_suffix('.part')
        part.write_text(json.dumps(dict(names=self.names, seen=sorted(self.seen), drawn=dict(self.drawn), last=self.last, about=self.about)))
        part.replace(self.file)

    # --- drawing, in the filler thread --------------------------------------------------------

    def choose(self):
        """``[(set, window)]``: the new ones first, the least drawn and newest of them; the others now and then."""
        with self.lock:
            able = [rid for rid in self.keys if rid not in self.gone]
        new = [rid for rid in able if self.drawn[rid] < self.quick and self.step - self.last.get(rid, -10 ** 9) >= self.gap]
        new.sort(key=lambda rid: (self.about[rid].get('source') == 'mass', self.drawn[rid], -self.about[rid]['taken_at']))  # Its own failures before made states: of those there are many more.
        old = [rid for rid in able if self.drawn[rid] >= self.quick and self.step - self.last.get(rid, 0) >= self.every]
        old.sort(key=lambda rid: self.last.get(rid, 0))
        aside = min(len(old), self.most // 4)  # Older answers are not crowded out by new ones.
        chosen = new[:self.most - aside]
        chosen += old[:self.most - len(chosen)]
        found = []
        for rid in chosen:
            name, keys = self.keys[rid]
            self.drawn[rid] += 1
            self.last[rid] = self.step
            self.about[rid].setdefault('first_drawn_at', int(time.time()))  # For the way from a failure to its first lesson (loop_numbers.py); taught some 8 batches later.
            keys = keys[:6] if self.rng.random() < .6 else keys  # Mostly the state itself.
            found.append((name, keys[self.rng.integers(len(keys))]))
        self.sft.mix.tally['windows of new answers, first times'] += min(len(new), self.most - aside)
        self.sft.mix.tally['windows of new answers'] += len(found)
        return found

    def batch(self, count):
        some = self.choose()
        if not some:
            self.draw.wrong = self.wrong
            return self.usual(count)
        self.draw.wrong = max(4, self.wrong - len(some))
        first, samples = self.usual(count - len(some)), {}
        for name in dict.fromkeys(name for name, _ in some):
            places, own = [i for i, (of, _) in enumerate(some) if of == name], self.sets[name]
            own.count = self.sft.corrections.count  # One numbering for all that use the renderers.
            samples.update(zip(places, [packet['sample'] for packet in own.packets([some[i][1] for i in places])]))
            self.sft.corrections.count = own.count
        second = default_collate([samples[i] for i in range(len(some))])
        second['images'] = second['images'].float().div_(255)
        second['noise_of'] = torch.arange(len(some))
        return join(first, second)

    def close(self):
        self.over.set()
        self.save()
