"""Attempts of the current weights for the planner comparison, made as a small guest beside the Gallery. Nothing is learned from them.

usage: attempts.py choose OUT            which starts, CPU only; writes OUT/starts.json
       attempts.py play OUT SERVER       plays them on an unused training-mode server; may be stopped, finished attempts are never lost
LEGO_ROOT says where the data are. OUT gets starts.json, attempts.jsonl (one line per finished attempt), decisions/<attempt>.npz, motion/<attempt>.npz.

Files beside this script: guest_off gives all memory back until it is removed; guest_pause only stops the GPU work. It gives the memory back by itself when
the machine has less than TIGHT GB available. While the Gallery uses the GPU it pauses after every batch, longer if the Gallery's own GPU time falls behind;
for that it stands still for 30 s of every 3 minutes and compares.
"""
from collections import Counter, defaultdict, deque
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import psutil

H, CODE = Path(__file__).parent, Path('/Users/matt/lego-robot-rl-main')
sys.path[:0] = [str(CODE / 'src'), str(CODE / 'scripts')]
ROOT = Path(os.environ['LEGO_ROOT'])
RUN, UPDATE, SLOTS, COUNT = 'grasp-rl-1', 25, 8, 128
TIGHT, ROOMY = 20, 32  # GB available: below the first everything is given back, above the second it is taken again.
GALLERY = re.compile(r'draw-things|her-lora', re.I)
say = lambda *a: print(time.strftime('%T'), *a, flush=True)


# ---------------------------------------------------------------- which starts

def labels(folders):
    """``{trajectory: dict(label, successes, episodes, ...)}`` from updates 5 to 25 of the training run.

    Its log names starts, not recordings. The starts were drawn from a seeded generator, so drawing them again gives the
    recordings. The random arm offsets that the servers wrote down prove it: every one must come out exactly.
    """
    import torch
    import train_rl
    from so101.rl_starts import Curriculum, Front

    state = torch.load(ROOT / f'outputs/{RUN}/training/state.pt', map_location='cpu', mmap=True, weights_only=False)
    late = {}
    for path in (ROOT / 'data/collection-logs/episode-tests').glob('rl-4-train/episodes-*.jsonl'):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if 'late_start' in row:
                late[row['start']] = row['late_start']
    tag = {name.split('-')[0] for name in late}
    assert len(tag) == 1
    tag, sent = tag.pop(), {}

    class Client:
        def add(self, name, trajectory, late):
            sent[name] = trajectory, late

    stock = train_rl.Stock(Client(), Curriculum([], dict(grasp=Front(2.25, 4.5)), 0, easier=0, whole=0), train_rl.Recordings(folders), 'grasp', 4, {})
    last, before, proven = max(int(name.split('-')[1]) for name in late), None, 0
    for n in range(1, last + 1):
        known = late.get(f'{tag}-{n}')
        before = -known['offset_s'] if known else before or 2.25
        stock.order(before, beside=stock.rng.random() < .5)
        if known:
            offset = np.asarray(sent[f's{stock.tag}-{n}'][1].get('joint_offset', np.zeros(6)))
            if not np.allclose(offset, known['joint_offset'], atol=1e-12):
                say('the draws no longer agree from start', n)
                last = n - 1
                break
            proven += bool(offset.any())
    found = {}
    for group in state['curriculum']['groups']:
        head, n = group['start'].split('-')
        if head != tag or int(n) > last or group['episodes'] < 8:
            continue
        s, row = group['successes'], late[group['start']]
        found[sent[f's{stock.tag}-{n}'][0]] = dict(label='all-fail' if s == 0 else 'all-pass' if s == 8 else 'mixed', successes=s, episodes=8, update=group['update'], before_s=-row['offset_s'], beside=bool(np.any(row['joint_offset'])))
    say(len(found), 'recordings with a label', Counter(row['label'] for row in found.values()), '|', last, 'starts drawn again,', proven, 'random offsets agree exactly')
    return found


def choose(out):
    from so101.off_path import beside_path
    from so101.policy_trial import start_tick
    from so101.sft_view import SftView, current
    from so101.trajectory_data import load_trajectory

    data = ROOT / 'data'
    view = SftView(data / 'sft/revisions' / current(data / 'sft'))
    held = {view.report['segments'][key]['trajectory'] for key in view.report['validation_segments']}
    blocked = {row['pile_sha256'] for row in view.report['reserved_entries']} | {row['pile_sha256'] for row in view.report['recordings'].values() if row['trajectory'] in held}
    names = sorted(row['trajectory'] for row in view.report['recordings'].values() if row['command'] == 'grasp' and row['trajectory'] not in held and row['pile_sha256'] not in blocked)
    rng, usable = np.random.default_rng(20261224), {}
    for name in names:
        t = load_trajectory(data / 'trajectories' / name)
        if len(t.parts) >= 40 or not (t.doc.get('engine') or {}).get('settings'):
            continue
        usable[name] = t.folder
    known = labels([usable[name] for name in sorted(usable)])
    order = [name for name in np.array(sorted(usable))[rng.permutation(len(usable))]]
    by = {kind: [name for name in order if known.get(name, {}).get('label') == kind] for kind in ('all-fail', 'mixed', 'all-pass')}
    say(len(usable), 'recordings on training piles under 40 pieces')

    def late_for(name, kind):
        """The exact ``late``, or None if the recording does not allow it."""
        if kind == 'whole':
            return dict(phase='approach', offset_s=0.), 0
        t, late, size = load_trajectory(usable[name]), dict(phase='close', offset_s=-2.5), 0
        try:
            tick = start_tick(t, **late)
        except ValueError:
            return None
        if kind == 'late beside':
            size = int(rng.choice((10, 15, 20)))
            change, why = beside_path(t, int(np.searchsorted(t.observation_ticks, tick)), size / 1e3, int(rng.integers(2 ** 31)))
            if why:
                return None
            late['joint_offset'] = change.tolist()
        return late, size

    # Whole and late in turn, on the path and beside it in turn, and the labels in turn within each: any first part is balanced.
    piles, rows, kinds = set(), [], ('all-fail', 'mixed', 'all-pass')
    want = [('whole', None) if i % 2 == 0 else ('late' if i % 4 == 1 else 'late beside', kinds[(i // 4) % 3]) for i in range(COUNT)]
    queue = {**{kind: deque(names) for kind, names in by.items()}, None: deque(name for name in order if name not in known)}
    for place, (kind, label) in [*enumerate(want), *enumerate(want), *enumerate(want)]:  # Two spares for every place, in case the server refuses a start.
        for source in (queue[label], queue[None]):
            chosen = None
            for _ in range(len(source)):
                name = source.popleft()
                if name.split('/')[0] in piles:
                    continue
                if (found := late_for(name, kind)) is None:
                    source.append(name)  # Perhaps for another kind.
                    continue
                chosen = name
                break
            if chosen:
                break
        if chosen is None:
            say('no start left for', kind, label)
            continue
        piles.add(chosen.split('/')[0])
        t = load_trajectory(usable[chosen])
        rows.append(dict(place=place, kind=kind, before_s=None if kind == 'whole' else 2.5, beside_mm=found[1], trajectory=chosen, recording_id=t.doc['recording_id'], late=found[0],
                         pieces=len(t.parts), target=t.command['target_index'], training_label=known.get(chosen)))
    names = Counter()
    for row in rows:
        row['name'] = f"p{row['place']:03}{'abc'[names[row['place']]]}"
        names[row['place']] += 1
    out.mkdir(parents=True, exist_ok=True)
    (out / 'starts.json').write_text(json.dumps(rows, indent=1))
    first = [row for row in rows if row['name'].endswith('a')]
    say(len(first), 'places,', len(rows) - len(first), 'spares,', len(piles), 'different piles')
    for part in (16, 32, 64, COUNT):
        say('first', part, Counter((row['kind'], (row['training_label'] or {}).get('label', 'no label')) for row in first[:part]).most_common())


# ---------------------------------------------------------------- being a guest

class Release(Exception):
    """Give the memory back."""


def gpu_seconds():
    """``{pid: seconds of GPU time so far}`` of every program, as the graphics driver counts them."""
    text = subprocess.run(['ioreg', '-r', '-c', 'AGXDeviceUserClient', '-l', '-w0'], capture_output=True, text=True, timeout=20).stdout
    found, spent = defaultdict(float), 0.
    for line in text.splitlines():
        if '"AppUsage"' in line:
            spent = sum(int(value) for value in re.findall(r'"accumulatedGPUTime"=(\d+)', line)) / 1e9
        elif '"IOUserClientCreator"' in line and (pid := re.search(r'pid (\d+)', line)):
            found[int(pid[1])] += spent
            spent = 0.
    return dict(found)


class Guest:
    ON, OFF = 150., 30.

    def __init__(self, workers=lambda: ()):
        self.workers, self.factor, self.own, self.since = workers, 2., 0., time.time()
        self.tight, self.busy, self.rates, self.peak, self.least = 0, False, dict(on=[], off=[]), 0., 999.
        self.state, self.quiet_until, self.finished = 'on', 0., lambda: None
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        """Every 10 s: memory, and how much GPU time the Gallery and this program got."""
        from so101.control_model.dense_render_memory import footprint

        before = when = None
        while True:
            try:
                free = psutil.virtual_memory().available / 1e9
                self.least, self.tight = min(self.least, free), self.tight + 1 if free < TIGHT else 0
                self.peak = max(self.peak, sum(footprint(pid) for pid in (os.getpid(), *self.workers())) / 1e9)
                state, now, spent = self.state, time.time(), gpu_seconds()
                pids = {p.pid for p in psutil.process_iter(['cmdline']) if GALLERY.search(' '.join(p.info['cmdline'] or ()))}
                if before is not None and state == self.state == self.was:
                    gone = now - when
                    theirs = [spent[pid] - before[pid] for pid in pids if pid in spent and pid in before]
                    self.busy = bool(theirs) and sum(theirs) / gone > .05
                    mine = sum(spent.get(pid, 0) - before.get(pid, 0) for pid in (os.getpid(), *self.workers())) / gone
                    if theirs and self.busy and gone < 20:
                        self.rates[state].append((sum(theirs) / gone, mine))
                elif not pids:
                    self.busy = False
                before, when, self.was = spent, now, state
            except Exception as error:
                print('watch:', repr(error)[:200], flush=True)
            time.sleep(10)

    was = None

    def wish(self):
        return 'release' if (H / 'guest_off').exists() or self.tight >= 2 else 'pause' if (H / 'guest_pause').exists() else 'go'

    def before(self):
        """Before every batch of decisions: save what is finished, and wait or give up the memory if somebody else needs the machine."""
        self.finished()
        if self.busy and time.time() - self.since > self.ON:
            self._compare()
        while (wish := self.wish()) != 'go':
            if wish == 'release':
                raise Release('guest_off' if (H / 'guest_off').exists() else f'less than {TIGHT} GB available')
            self.state = 'off'
            time.sleep(2)
        self.state = 'on'

    def _compare(self):
        """Stand still for a moment and see whether the Gallery gets more of the GPU without this program."""
        self.state, end = 'off', time.time() + self.OFF
        while time.time() < end and self.wish() == 'go':
            time.sleep(1)
        on, off = (np.array(self.rates[state][-12:]) for state in ('on', 'off'))
        if len(on) >= 3 and len(off) >= 2:
            share = on[:, 0].mean() / off[:, 0].mean()
            self.factor = float(np.clip(self.factor * (1.6 if share < .8 else 1 / 1.3 if share > .92 else 1), .5, 12))
            say(f'the Gallery gets {on[:, 0].mean():.2f} GPU seconds per second beside this and {off[:, 0].mean():.2f} alone, so {share:.0%}; this program {on[:, 1].mean():.2f}; pause after a batch {self.factor:.1f} times its length')
        self.since = time.time()

    def after(self, spent):
        if self.busy:
            time.sleep(min(self.factor * spent, 20))


# ---------------------------------------------------------------- playing

def client_class():
    from so101.episode_client import EpisodeClient

    class Client(EpisodeClient):
        """Knows what each slot is doing, so that it can be stopped in the middle and used again, also by a new process."""

        def __init__(self, folder, memory):
            super().__init__(folder)
            self.now, self.memory = {}, memory
            if memory.exists():
                old = json.loads(memory.read_text())
                if old['server'] == str(folder):
                    self.changes = old['changes']
                    self.number, self.now = ({int(slot): value for slot, value in old[key].items()} for key in ('number', 'now'))
                    # A request that was sent and whose answer nobody took is still open.
                    self.waiting = {slot: n for slot, n in self.number.items() if any((self.folder / f'{kind}-{slot}-{n}.npz').exists() for kind in ('act', 'seen'))}

        def _keep(self):
            part = self.memory.with_suffix('.tmp')
            part.write_text(json.dumps(dict(server=str(self.folder), changes=self.changes, number=self.number, now=self.now)))
            part.replace(self.memory)

        def _change(self, info):
            super()._change(info)
            self._keep()

        def _ask(self, slot, info, **arrays):
            super()._ask(slot, info, **arrays)
            self.now[slot] = self.now.get(slot) or 'asked'  # Until the answer names it.
            self._keep()

        def begin(self, slot, episode, start, keep_motion=False):
            super().begin(slot, episode, start, keep_motion)
            self.now[slot] = episode

        def answers(self):
            found = super().answers()
            for slot, info, _ in found:
                self.now[slot] = info.get('episode')
            if found:
                self._keep()
            return found

        def empty(self, patience=600.):
            until = time.time() + patience
            while self.waiting or any(self.now.values()):
                for slot, episode in self.now.items():
                    if episode and slot not in self.waiting:
                        self.abandon(slot, episode)
                self.answers()
                time.sleep(.02)
                if time.time() > until:
                    raise TimeoutError('the slots do not become free')

    return Client


def policy_class():
    from so101.rollout_policy import ROWS, BatchPolicy
    from so101.trajectory_data import decode_actions, decode_joints, encode_joints

    class Policy(BatchPolicy):
        guest = None

        def decide(self, samples, seeds, noise_scale=0.):
            self.guest.before()
            began = time.perf_counter()
            found = super().decide(samples, seeds, noise_scale)
            self.guest.after(time.perf_counter() - began)
            return found

        def targets(self, chunk, previous_applied, limits):
            """What is sent, as a view of the whole plan."""
            last = encode_joints(previous_applied, limits).astype(np.float32)
            return decode_joints(decode_actions(chunk, last, self.normalization), limits)[:ROWS]

    return Policy


SEEN = ('images', 'history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')


def save(out, episode, row, server, weights):
    """One finished attempt: first its files, then its line, so that a line always means complete files."""
    decisions = [d for d in episode.decisions if 'targets' in d]
    (out / 'decisions').mkdir(exist_ok=True), (out / 'motion').mkdir(exist_ok=True)
    arrays = dict(time_s=np.array([d['time_s'] for d in decisions]), applied_before_rad=np.array([d['applied'] for d in decisions]), plan_rad=np.array([d['targets'].base for d in decisions]),
                  rows_carried_out=np.array([d['rows'] for d in decisions]), seed=np.array([d['seed'] for d in decisions]), roles=np.array([[str(r) for r in np.ravel(d['sample']['roles'])] for d in decisions]))
    arrays.update({key: np.array([np.asarray(d['sample'][key]) for d in decisions]) for key in SEEN})
    np.savez_compressed(out / 'decisions' / f'{episode.name}.npz', **arrays)
    motion = server / 'motion' / f'{episode.name}.npz'
    if motion.exists():
        shutil.copyfile(motion, out / 'motion' / motion.name)
    line = dict(attempt=episode.name, success=episode.success, **{k: v for k, v in row.items() if k not in ('name', 'place')}, seed=episode.seed, decisions=len(decisions), motion=motion.exists(), weights=weights, added_noise=0., outcome=episode.outcome)
    with (out / 'attempts.jsonl').open('a') as file:
        file.write(json.dumps(line) + '\n')
    for d in episode.decisions:
        d.pop('sample', None)


def play_all(out, server):
    import torch
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import Episode, Known, Renders, play
    from so101.trajectory_data import load_trajectory

    began, starts = time.time(), json.loads((out / 'starts.json').read_text())
    lines = [json.loads(line) for line in (out / 'attempts.jsonl').read_text().splitlines()] if (out / 'attempts.jsonl').exists() else []
    done = {int(line['attempt'][1:4]) for line in lines if line['success'] is not None}
    folder = ROOT / f'outputs/{RUN}/training/weights-{UPDATE}'
    weights = dict(name=f'{RUN}/weights-{UPDATE}', sha256=hashlib.sha256((folder / 'model.pt').read_bytes()).hexdigest())
    hello = out / 'server.json'  # The server says it once only.
    known_server = json.loads(hello.read_text()) if hello.exists() else {}
    client = client_class()(server, out / 'client.json')
    if known_server.get('server') == str(server):
        info = known_server['info']
        client.empty()
        for _ in client.prepared():
            pass
    else:
        info = client.hello()
        hello.write_text(json.dumps(dict(server=str(server), info=info)))
    if info['mode'] != 'training':
        raise SystemExit('training starts need a server in training mode')
    say('server', info, '|', len(done), 'places done before | weights', weights)
    spare = defaultdict(deque)
    for row in starts:
        if row['place'] not in done:
            spare[row['place']].append(row)
    ready, known, open_ = {}, {}, {}

    def order(place):
        if spare[place]:
            row = open_[place] = spare[place].popleft()
            client.add(row['name'], row['trajectory'], row['late'])
        else:
            say('place', place, 'has no start left')

    def fill():
        for answer in client.prepared():
            place = int(answer['start'][1:4])
            if open_.get(place, {}).get('name') != answer['start']:
                continue  # Asked for by an earlier process.
            row = open_.pop(place)
            if answer.get('ready'):
                t = load_trajectory(ROOT / 'data/trajectories' / row['trajectory'])
                ready[place], known[row['name']] = row, Known(t.folder, t.joint_limits)
            else:
                say(row['name'], 'refused:', answer['refused'][:120])
                order(place)

    for place in sorted(spare):
        order(place)
    renders = loaded = policy = None
    guest = Guest(lambda: [p.pid for p in renders.processes] if renders else [])
    torch.mps.set_per_process_memory_fraction(10 * 2 ** 30 / torch.mps.recommended_max_memory())
    count, errors, last_word = len(done), Counter(), time.time()
    while ready or open_:
        fill()
        if guest.wish() == 'release' or (renders is None and psutil.virtual_memory().available / 1e9 < ROOMY):
            guest.state = 'off'
            time.sleep(5)
            if time.time() - last_word > 1200:
                client.drop('nothing')  # The server ends after two hours without a word.
                last_word = time.time()
            continue
        last_word = time.time()
        some = sorted(ready)[:24]
        if len(some) < min(16, len(ready) + len(open_)):
            time.sleep(1)
            continue
        if renders is None:
            loaded = load_entity_checkpoint(folder, 'mps')
            loaded[0].float().eval()
            policy = policy_class()(loaded, sizes=(4, 8))
            policy.guest, renders = guest, Renders(1, loaded[1], loaded[2], kept=4)
            say('model loaded')
        episodes = [Episode(ready[p]['name'], ready[p]['name'], seed=9000 + p, keep_motion=True) for p in some]
        rows, saved = {ready[p]['name']: ready[p] for p in some}, set()

        def finished():
            nonlocal count
            for episode in episodes:
                if episode.outcome is None or episode.name in saved:
                    continue
                saved.add(episode.name)
                place = int(episode.name[1:4])
                if episode.success is None:
                    errors[place] += 1
                    say(episode.name, 'error:', episode.outcome['error'][:150])
                    if errors[place] >= 2:
                        ready.pop(place, None)
                    continue
                save(out, episode, rows[episode.name], server, weights)
                ready.pop(place, None)
                count += 1
                if count % 8 == 0:
                    say(f'{count} of {COUNT} attempts; {(time.time() - began) / 60:.0f} min; this program at most {guest.peak:.1f} GB, least available {guest.least:.0f} GB')

        guest.finished = finished
        try:
            play(episodes, known, [(client, dict(info, slots=min(SLOTS, info['slots'])))], policy, renders, keep=True, most=8, silence=4 * 3600.)
        except Release as why:
            say('gives the memory back:', why)
        finally:
            finished()
        client.empty()
        if guest.wish() == 'release':
            renders.close()
            renders = loaded = policy = None
            gc.collect()
            torch.mps.empty_cache()
            guest.state = 'off'
            say(f'memory given back, {psutil.virtual_memory().available / 1e9:.0f} GB available; waits')
    client.finish()
    if renders:
        renders.close()
    rows = [json.loads(line) for line in (out / 'attempts.jsonl').read_text().splitlines()]
    for kind in ('whole', 'late', 'late beside'):
        some = [row for row in rows if row['kind'] == kind]
        say(kind, sum(row['success'] for row in some), 'of', len(some), {label: f"{sum(r['success'] for r in part)}/{len(part)}" for label in ('all-fail', 'mixed', 'all-pass', None) if (part := [r for r in some if (r['training_label'] or {}).get('label') == label])})
    say('ALL DONE,', len(rows), 'attempts', f'{(time.time() - began) / 60:.0f} min, at most {guest.peak:.1f} GB')


if __name__ == '__main__':
    choose(Path(sys.argv[2])) if sys.argv[1] == 'choose' else play_all(Path(sys.argv[2]), Path(sys.argv[3]))
