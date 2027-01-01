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
        self.lines, self.line_drawn = number('FRESH_LINES', 0), Counter(state.get('line_drawn', {}))  # At least so many windows a step from whole distance sets (coordinator, Jan 1 04:20Z): one direction, several distances, all in the same step.
        self.retries = [int(x) for x in os.environ.get('FRESH_RETRY', '0,0').split(',')]  # So many windows a step just after an empty closing: too high, at the right height.
        self.far, self.ends = number('FRESH_FAR', 0), number('FRESH_ENDS', 0)  # So many windows a step of far pieces, and of places at the end of the way (262ce8a1, Jan 1 11:36Z).
        held = W / 'held-sets.json'  # Piles whose answers are never drawn: the distance is measured on their sets.
        self.held = set(json.loads(held.read_text())['piles']) if held.exists() else set()
        if (W / 'far-test.json').exists():
            self.held |= set(json.loads((W / 'far-test.json').read_text())['piles'])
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
        self.gone = gone | {rid for rid, about in self.about.items() if about['trajectory'].split('/')[0] in self.held}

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
                self.about[rid] = {key: by[trajectory].get(key) for key in ('trajectory', 'command', 'kind', 'source', 'from_attempt', 'made_at', 'list', 'line', 'ruler', 'depth_mm', 'place')} | dict(taken_at=time.time(), step=self.step)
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
        part.write_text(json.dumps(dict(names=self.names, seen=sorted(self.seen), drawn=dict(self.drawn), last=self.last, line_drawn=dict(self.line_drawn), about=self.about)))
        part.replace(self.file)

    # --- drawing, in the filler thread --------------------------------------------------------

    def retry_kinds(self):
        """``{trajectory: [kind, mm from the robot]}`` of retry_kinds.py, read anew when it was written anew."""
        file = W / 'retry-kinds.json'
        stamp = file.stat().st_mtime if file.exists() else None
        if stamp != getattr(self, 'kinds_of', 0):
            self.kinds, self.kinds_of = {key: value for key, value in json.loads(file.read_text()).items() if value} if stamp else {}, stamp
        return self.kinds

    def reach(self):
        """``{trajectory: [mm from the robot to the piece, to the goal]}`` of lesson_reach.py, read anew when it was written anew."""
        file = W / 'lesson-reach.json'
        stamp = file.stat().st_mtime if file.exists() else None
        if stamp != getattr(self, 'reach_of', 0):
            self.reaches, self.reach_of = {key: value for key, value in json.loads(file.read_text()).items() if value} if stamp else {}, stamp
        return self.reaches

    def first(self, own):
        """How many turns a distance set is ahead: 2 with a far piece, 1 if it reaches beyond 95 mm (only with FRESH_FAR)."""
        if not self.far:
            return 0
        away = max((self.reach().get(self.about[rid]['trajectory']) or [0])[0] for rid in own)
        return (2 if away > 280 else 0) + (max(self.about[rid].get('depth_mm') or 0 for rid in own) >= 95)

    def portion(self, own, count, found, name, moments=6):
        """``count`` of these lessons, the least drawn first, each at most every 40 steps; mostly near their beginning."""
        own = [rid for rid in own if rid not in self.chosen and self.step - self.last.get(rid, -10 ** 9) >= 40]
        own = [own[i] for i in self.rng.permutation(len(own))]
        own.sort(key=lambda rid: (self.drawn[rid], self.last.get(rid, -1)))
        for rid in own[:count]:
            of, keys = self.keys[rid]
            self.chosen.add(rid)
            self.drawn[rid] += 1
            self.last[rid] = self.step
            self.about[rid].setdefault('first_drawn_at', int(time.time()))
            keys = keys[:moments] if self.rng.random() < .6 else keys
            found.append((of, keys[int(self.rng.integers(len(keys)))]))
        self.sft.mix.tally[name] += min(len(own), count)

    def choose(self):
        """``[(set, window)]``: the new ones first, the least drawn and newest of them; the others now and then."""
        with self.lock:
            able = [rid for rid in self.keys if rid not in self.gone]
        found, self.sets_of, self.chosen = [], [], set()
        if self.lines:
            of = {}
            for rid in able:
                if self.about[rid].get('line'):
                    of.setdefault(self.about[rid]['line'], []).append(rid)
            able = [rid for rid in able if not self.about[rid].get('line')]
            waits = [line for line, own in of.items() if len(own) >= 3 and max(self.step - self.last.get(rid, -10 ** 9) for rid in own) >= self.gap]
            order, partner, waits = [], {}, set(waits)
            for row in lines_of(L.parent / 'work/sight-sets/pairs.jsonl'):  # Small near and large far, equally large in the picture (21f1f7ff, Jan 1): both sets in the same step, so only studs and tubes tell them apart.
                one, two = row['lines']
                if one in waits and two in waits:
                    partner[one], partner[two] = two, one
            for line in sorted(self.rng.permutation(sorted(waits)), key=lambda line: self.line_drawn[line] - self.first(of[line])):
                for own in (str(line), partner.get(str(line))):
                    if own and own not in order:
                        order.append(own)
            for line in order:
                if len(found) >= self.lines and partner.get(line) not in self.sets_of:
                    break
                if line in self.sets_of:
                    continue
                self.sft.mix.tally['sets drawn with their pair'] += partner.get(line) in self.sets_of
                self.line_drawn[line] += 1
                at = int(self.rng.integers(4))  # The same moment after the start for every distance.
                for rid in sorted(of[line], key=lambda rid: self.about[rid].get('depth_mm') or 0):
                    name, keys = self.keys[rid]
                    self.drawn[rid] += 1
                    self.last[rid] = self.step
                    self.about[rid].setdefault('first_drawn_at', int(time.time()))
                    found.append((name, keys[min(at, len(keys) - 1)]))
                    self.sets_of.append(line)
                self.sft.mix.tally['whole distance sets'] += 1
            self.sft.mix.tally['windows of distance sets'] += len(found)
        for kind, count in zip(('high', 'right height'), self.retries):  # Hands just after an empty closing (coordinator, Jan 1 08:20Z): the model mostly repeats its error there, and these lessons had nearly dropped out of the draw. Half of them beyond 28 cm from the robot, where there are any.
            own = [rid for rid in able if (self.retry_kinds().get(self.about[rid]['trajectory']) or [None])[0] == kind and self.step - self.last.get(rid, -10 ** 9) >= 40]
            own = [own[i] for i in self.rng.permutation(len(own))]
            own.sort(key=lambda rid: self.last.get(rid, -1))  # Longest not seen first, by chance among equals.
            far = [rid for rid in own if self.kinds[self.about[rid]['trajectory']][1] > 280][:count // 2]
            for rid in far + [rid for rid in own if rid not in far][:count - len(far)]:
                name, keys = self.keys[rid]
                self.drawn[rid] += 1
                self.last[rid] = self.step
                self.about[rid].setdefault('first_drawn_at', int(time.time()))
                found.append((name, keys[int(self.rng.integers(min(3, len(keys))))]))  # The state itself: the jaws are still shut there.
                self.sft.mix.tally[f'after an empty closing, {kind}' + (', far' if rid in far else '')] += 1
        if self.far:
            reach = lambda rid, i: (self.reach().get(self.about[rid]['trajectory']) or [0, 0])[i] or 0
            self.portion([rid for rid in able if reach(rid, 0) > 280], self.far, found, 'far pieces, single')
        if self.ends:
            end = [rid for rid in able if self.about[rid]['command'] == 'place' and (self.about[rid].get('kind') or '').split(',')[0].split(': ')[0] in ('held', 'let go beside', 'opens beside', 'lowers beside')]
            pairs = [rid for rid in end if 'moves over it, then opens' in self.about[rid]['kind'] or self.about[rid]['kind'] == 'held: at its goal, opens']  # 05e6eddd's: low beside or over its goal.
            self.portion(pairs, self.ends // 2, found, 'places at the end, beside or over the goal')
            self.portion(end, self.ends - self.ends // 2, found, 'places at the end, others')
        most = self.most - len(found)
        able = [rid for rid in able if rid not in self.chosen]
        new = [rid for rid in able if self.drawn[rid] < self.quick and self.step - self.last.get(rid, -10 ** 9) >= self.gap]
        new.sort(key=lambda rid: (self.about[rid].get('source') == 'mass', self.drawn[rid], -self.about[rid]['taken_at']))  # Its own failures before made states: of those there are many more.
        old = [rid for rid in able if self.drawn[rid] >= self.quick and self.step - self.last.get(rid, 0) >= self.every]
        old.sort(key=lambda rid: self.last.get(rid, 0))
        aside = min(len(old), most // 4)  # Older answers are not crowded out by new ones.
        chosen = new[:most - aside]
        chosen += old[:most - len(chosen)]
        for rid in chosen:
            name, keys = self.keys[rid]
            self.drawn[rid] += 1
            self.last[rid] = self.step
            self.about[rid].setdefault('first_drawn_at', int(time.time()))  # For the way from a failure to its first lesson (loop_numbers.py); taught some 8 batches later.
            keys = keys[:6] if self.rng.random() < .6 else keys  # Mostly the state itself.
            found.append((name, keys[self.rng.integers(len(keys))]))
        self.sft.mix.tally['windows of new answers, first times'] += min(len(new), most - aside)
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
        same = self.sets_of + [None] * (len(some) - len(self.sets_of))  # The distances of one set get the same noise: only the distance differs.
        second['noise_of'] = torch.tensor([i if line is None else same.index(line) for i, line in enumerate(same)])
        return join(first, second)

    def close(self):
        self.over.set()
        self.save()
