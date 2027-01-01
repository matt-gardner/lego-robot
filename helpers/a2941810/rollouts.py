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

H, CODE = Path(__file__).parent, Path(os.environ.get('CODE', os.environ.get('CHECKOUTS', '') + '/lego-robot-rl-main'))
sys.path[:0] = [str(CODE / 'src'), str(CODE / 'scripts')]
ROOT = Path(os.environ['LEGO_ROOT'])
RUN, UPDATE, SLOTS, COUNT = 'grasp-rl-1', 25, int(os.environ.get('SLOTS', 32)), 800
WORKERS, MOST = int(os.environ.get('WORKERS', 4)), int(os.environ.get('MOST', 16))
TIGHT, ROOMY = .16 * psutil.virtual_memory().total / 1e9, .25 * psutil.virtual_memory().total / 1e9  # GB available: below the first everything is given back, above the second it is taken again.
SWAP = psutil.swap_memory().used / 1e9
GALLERY = re.compile(r'draw-things|her-lora', re.I)
say = lambda *a: print(time.strftime('%T'), *a, flush=True)


# ---------------------------------------------------------------- which starts

def choose(out):
    """Four commands in turn, from rest and from a random moment in turn, each on another training pile while there are any."""
    from so101.demo_recorder import DT
    from so101.off_path import FREE, beside_path
    from so101.policy_trial import start_tick
    from so101.sft_view import SftView, current, upcoming_piles
    from so101.trajectory_data import load_trajectory

    data = ROOT / 'data'; view = SftView(data / 'sft/revisions' / current(data / 'sft')); report = view.report
    held = {report['segments'][key]['trajectory'] for key in report['validation_segments']}
    blocked = {row['pile_sha256'] for row in report['reserved_entries']} | {row['pile_sha256'] for row in report['recordings'].values() if row['trajectory'] in held} | set(report.get('validation_piles', {}).values()) | set(upcoming_piles(data / 'sft').values())
    names = {name.split('/')[0] for name in held} | set(report.get('validation_piles', {})) | set(upcoming_piles(data / 'sft'))
    rng, by = np.random.default_rng(20261225), defaultdict(list)
    for row in report['recordings'].values():
        if row['trajectory'] not in held and row['pile_sha256'] not in blocked and row['trajectory'].split('/')[0] not in names: by[row['command']].append(row['trajectory'])
    say({command: (len(own), len({n.split('/')[0] for n in own})) for command, own in by.items()}, '(recordings, piles)')
    queue = {command: deque(sorted(own)[i] for i in rng.permutation(len(own))) for command, own in by.items()}
    used, rows, refused, commands = set(), [], Counter(), ('grasp', 'view', 'place', 'push')

    def start(name, late):
        t = load_trajectory(data / 'trajectories' / name)
        if len(t.parts) >= 40 or not (t.doc.get('engine') or {}).get('settings'): return None
        phases, ticks = t['tick_phase'], t.observation_ticks; first = int(ticks[np.searchsorted(ticks, round(.5 / DT) + 1)]); last = len(phases) - 1
        tick = first if not late else int(ticks[np.searchsorted(ticks, first + (last - first) * rng.uniform(.1, .75))])
        begin = tick
        while begin and phases[begin - 1] == phases[tick]: begin -= 1
        found = dict(phase=str(phases[tick]), offset_s=round((tick - begin) * DT, 4), occurrence=sum(1 for k in range(begin) if phases[k] == phases[tick] and (k == 0 or phases[k - 1] != phases[k]))); beside = 0
        try:
            if start_tick(t, **found) != tick: return None
        except ValueError: return None
        if late and phases[tick] in FREE and rng.random() < .6:
            size = int(rng.choice((10, 15, 20, 30))); change, why = beside_path(t, int(np.searchsorted(ticks, tick)), size / 1e3, int(rng.integers(2 ** 31)))
            if not why: found['joint_offset'], beside = change.tolist(), size
        return t, found, beside, tick * DT, (last - tick) * DT

    for place in range(COUNT):
        command, late = commands[place % 4], (place // 4) % 2 == 1; own = queue[command]
        for again in range(2 * len(own)):
            name = own.popleft()
            if name.split('/')[0] in used and again < len(own): own.append(name); continue
            if (got := start(name, late)) is None: refused[command] += 1; continue
            t, found, beside, at, left = got; used.add(name.split('/')[0])
            rows.append(dict(name=f'p{place:03}a', place=place, command=command, kind='whole' if not late else 'late beside' if beside else 'late', phase=found['phase'], start_s=at, recording_left_s=left, beside_mm=beside, trajectory=name, recording_id=t.doc['recording_id'], late=found, pieces=len(t.parts), target=t.command['target_index'])); break
    out.mkdir(parents=True, exist_ok=True); (out / 'starts.json').write_text(json.dumps(rows, indent=1))
    say(len(rows), 'starts on', len(used), 'piles', Counter((r['command'], r['kind']) for r in rows).most_common(), 'unusable', dict(refused)); say(Counter((r['command'], r['phase']) for r in rows if r['kind'] != 'whole').most_common())


def more(out):
    """For the next window: grasp, place and push from rest that were not played yet, and late starts 1 to 3 s before the hand closes on or strikes the piece, half of them beside the path."""
    from so101.demo_recorder import DT
    from so101.off_path import beside_path
    from so101.policy_trial import start_tick
    from so101.trajectory_data import load_trajectory

    data, old = ROOT / 'data', json.loads((out / 'starts.json').read_text()); (out / 'starts-first.json').exists() or (out / 'starts-first.json').write_text(json.dumps(old, indent=1))
    old = json.loads((out / 'starts-first.json').read_text()); played = {json.loads(line)['attempt'] for line in (out / 'attempts.jsonl').read_text().splitlines()}
    piles = {r['trajectory'].split('/')[0] for r in old if r['name'] in played}; rng = np.random.default_rng(20261226)
    left = [r for r in old if r['name'] not in played and r['command'] != 'view']; whole = [r for r in left if r['kind'] == 'whole']; late, used, place, why_not = [], set(), 800, Counter()
    source = [r for r in left if r['kind'] != 'whole']; source = [source[i] for i in rng.permutation(len(source))] + [whole[i] for i in rng.permutation(len(whole))]; keep = {r['name'] for r in whole[:200]}
    for r in source:
        if place > 999 or r['name'] in keep: continue
        pile = r['trajectory'].split('/')[0]
        if pile in piles or pile in used: continue
        t = load_trajectory(data / 'trajectories' / r['trajectory']); phases, ticks = t['tick_phase'], t.observation_ticks; phase = 'push' if r['command'] == 'push' else 'close'
        if phase not in phases: why_not['no ' + phase] += 1; continue
        found, beside = dict(phase=phase, offset_s=-round(float(rng.uniform(1., 3.)), 2), occurrence=0), 0
        try: tick = start_tick(t, **found)
        except ValueError: why_not['too early'] += 1; continue
        if tick * DT < 1.1: why_not['too early'] += 1; continue
        if place % 2:
            size = int(rng.choice((10, 15, 20, 30))); change, why = beside_path(t, int(np.searchsorted(ticks, tick)), size / 1e3, int(rng.integers(2 ** 31)))
            if why: why_not['not beside'] += 1
            else: found['joint_offset'], beside = change.tolist(), size
        used.add(pile); late.append(dict(r, name=f'p{place}a', place=place, kind='late beside' if beside else 'late', phase=phase, start_s=tick * DT, recording_left_s=(len(phases) - 1 - tick) * DT, beside_mm=beside, late=found)); place += 1
    first = [r for r in whole if r['name'] in keep and r['trajectory'].split('/')[0] not in used]
    rows = [r for pair in zip(late, first) for r in pair]; rows += late[len(first):] + first[len(late):]
    (out / 'starts.json').write_text(json.dumps(rows, indent=1)); say(len(rows), 'starts,', len({r['trajectory'].split('/')[0] for r in rows}), 'piles', Counter((r['command'], r['kind']) for r in rows).most_common(), dict(why_not))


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
    ON, OFF, compared = 150., 30., 0

    def __init__(self, workers=lambda: ()):
        self.loaded = lambda: bool(workers()); self.workers, self.factor, self.own, self.since = workers, .5, 0., time.time()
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
                total = sum(footprint(pid) for pid in (os.getpid(), *self.workers())) / 1e9
                self.peak = max(self.peak, total)
                if total > float(os.environ.get('LIMIT', 1000)):  # Agreed with the Gallery. Stays off until the file is deleted by hand.
                    (H / 'rollouts_over').write_text(f'{total:.1f} GB\n')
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
        return 'release' if (H / 'rollouts_off').exists() or (H / 'rollouts_over').exists() or (H / 'guest_off').exists() or not (H / 'rollouts_go').exists() or self.tight >= 2 or (self.loaded() and psutil.swap_memory().used / 1e9 > SWAP + .5) else 'pause' if (H / 'guest_pause').exists() else 'go'

    def before(self):
        """Before every batch of decisions: save what is finished, and wait or give up the memory if somebody else needs the machine."""
        self.finished()
        if self.busy and time.time() - self.since > (self.ON if self.compared < 5 else 600.):
            self._compare()
        while (wish := self.wish()) != 'go':
            if wish == 'release':
                raise Release('rollouts_off' if (H / 'rollouts_off').exists() else f'{psutil.virtual_memory().available / 1e9:.0f} GB available, swap {psutil.swap_memory().used / 1e9:.1f} GB against {SWAP:.1f} at the start')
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
            keep = float((H / 'guest_keep').read_text()) if (H / 'guest_keep').exists() else .855  # Share of its speed alone that the other program is to keep, as agreed with it.
            self.factor = float(np.clip(self.factor * (1.6 if share < keep - .025 else 1 / 1.4 if share > keep + .025 else 1), .1 if keep < .8 else .5, 12))
            say(f'the Gallery gets {on[:, 0].mean():.2f} GPU seconds per second beside this and {off[:, 0].mean():.2f} alone, so {share:.0%}; this program {on[:, 1].mean():.2f}; pause after a batch {self.factor:.1f} times its length')
        self.since = time.time(); self.compared += 1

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
        guest, moves = None, {}  # moves: {seed of a decision: (pose in degrees, 0 to go there or 1 to stand)}

        def decide(self, samples, seeds, noise_scale=0.):
            self.guest.before()
            began = time.perf_counter(); self.gap = getattr(self, 'gap', 0.) + began - getattr(self, 'left', began)
            found = super().decide(samples, seeds, noise_scale)
            self.spent, self.count, self.batches = getattr(self, 'spent', 0.) + time.perf_counter() - began, getattr(self, 'count', 0) + len(samples), getattr(self, 'batches', 0) + 1
            if self.batches % 40 == 0: say(f'{self.batches} batches, {self.count / self.batches:.1f} decisions each, {self.spent / self.batches:.1f} s of deciding and {self.gap / self.batches:.1f} s between, pauses included')
            self.left = time.perf_counter(); self.guest.after(self.left - began)
            self.asked = deque(seeds)  # play_steps asks for the targets in this order.
            return found

        def targets(self, chunk, previous_applied, limits):
            """What is sent, as a view of the whole plan."""
            pose, step = self.moves.get(self.asked.popleft(), (None, 0))
            if pose is not None:  # "From anywhere": first the arm is moved to its pose (1.6 s), then it stands 0.5 s, then the model begins.
                to = np.clip(np.radians(pose), limits[:, 0], limits[:, 1]); u = np.linspace(0, 1, 50)[:, None] if step == 0 else np.ones((50, 1))
                whole = np.asarray(previous_applied, float) + (to - previous_applied) * u * u * (3 - 2 * u)
                return whole[:] if step == 0 else whole[:ROWS]
            last = encode_joints(previous_applied, limits).astype(np.float32)
            whole = decode_joints(decode_actions(chunk, last, self.normalization), limits)
            return whole[:through_the_closing(whole)] if os.environ.get('THROUGH') == '1' else whole[:ROWS]

    def through_the_closing(plan):
        """Trial C (coordinator, Dec 31): a plan that shuts the jaws while the hand is low is carried out to the end of the closing. Decided from the plan and the arm alone; nothing about the piece."""
        from push_panel import hand
        jaw = plan[:, 5]
        begins = np.flatnonzero(jaw < jaw[0] - .1)
        if not len(begins) or jaw[0] < -.05 or min(hand(plan[0])[2], hand(plan[begins[0]])[2]) > .05:
            return ROWS
        still = [i for i in range(begins[0], len(jaw) - 3) if jaw[i] - jaw[i + 3] < .01]
        return max(ROWS, min(len(plan), (still[0] if still else len(jaw)) + 3))

    return Policy


SEEN = ('images', 'history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')


def save(out, episode, row, server, weights):
    """One finished attempt: first its files, then its line, so that a line always means complete files."""
    decisions = [d for d in episode.decisions if 'targets' in d]
    (out / 'decisions').mkdir(exist_ok=True), (out / 'motion').mkdir(exist_ok=True)
    arrays = dict(time_s=np.array([d['time_s'] for d in decisions]), applied_before_rad=np.array([d['applied'] for d in decisions]), plan_rad=np.array([d['targets'].base for d in decisions]),
                  rows_carried_out=np.array([d['rows'] if d is decisions[-1] else len(d['targets']) for d in decisions]), seed=np.array([d['seed'] for d in decisions]), roles=np.array([[str(r) for r in np.ravel(d['sample']['roles'])] for d in decisions]))
    arrays.update({key: np.array([np.asarray(d['sample'][key]) for d in decisions]) for key in SEEN})
    np.savez_compressed(out / 'decisions' / f'{episode.name}.npz', **arrays)
    motion = server / 'motion' / f'{episode.name}.npz'
    if motion.exists():
        shutil.copyfile(motion, out / 'motion' / motion.name)
    states = server / 'states' / f'{episode.name}.states'  # Of failed attempts, from a server with --states.
    if states.exists() and os.environ.get('KEEP_STATES', '0') == '0':  # 82 MB a play; both planners repeat an attempt from its start on the same engine build instead (Dec 31).
        states.unlink()
    elif states.exists():
        (out / 'states').mkdir(exist_ok=True)
        shutil.move(states, out / 'states' / states.name)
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
    folder = ROOT / 'outputs' / os.environ.get('WEIGHTS', f'{RUN}/training/weights-{UPDATE}')
    weights = dict(name=os.environ.get('WEIGHTS', f'{RUN}/weights-{UPDATE}'), sha256=hashlib.sha256((folder / 'model.pt').read_bytes()).hexdigest())
    shared = H / 'servers' / server.name  # The server counts its requests and says hello once only, so every folder and process shares this.
    shared.mkdir(parents=True, exist_ok=True)
    hello = shared / 'server.json'
    known_server = json.loads(hello.read_text()) if hello.exists() else {}
    client = client_class()(server, shared / 'client.json')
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
                t = load_trajectory(Path(os.environ.get('RECORDINGS', ROOT / 'data')) / 'trajectories' / row['trajectory'])
                ready[place], known[row['name']] = row, Known(t.folder, t.joint_limits)
            else:
                say(row['name'], 'refused:', answer['refused'][:120])
                order(place)

    coming = deque(dict.fromkeys(row['place'] for row in starts if row['place'] in spare))
    turn = {place: i for i, place in enumerate(coming)}

    def ask():
        while coming and len(open_) + len(ready) < 8 * SLOTS: order(coming.popleft())

    renders = loaded = policy = None
    guest = Guest(lambda: [p.pid for p in renders.processes] if renders else [])
    torch.mps.set_per_process_memory_fraction((14 if MOST > 12 else 10) * 2 ** 30 / torch.mps.recommended_max_memory())
    count, errors, last_word = len(done), Counter(), time.time()
    ask()
    while (ready or open_ or coming) and not (H / 'rollouts_finish').exists():
        fill(); ask()
        if guest.wish() == 'release' or (renders is None and psutil.virtual_memory().available / 1e9 < ROOMY):
            guest.state = 'off'
            time.sleep(5)
            if time.time() - last_word > 1200:
                client.drop('nothing')  # The server ends after two hours without a word.
                last_word = time.time()
            continue
        last_word = time.time()
        some = sorted(ready, key=turn.get)[:8 * SLOTS]
        if len(some) < min(3 * SLOTS, len(ready) + len(open_) + len(coming)):
            time.sleep(1)
            continue
        if renders is None:
            global SWAP
            SWAP = psutil.swap_memory().used / 1e9  # What is swapped before this program loads is not its doing.
            loaded = load_entity_checkpoint(folder, 'mps')
            loaded[0].float().eval()
            policy = policy_class()(loaded, sizes=tuple(sorted({4, 8, MOST})))
            policy.guest, renders = guest, Renders(WORKERS, loaded[1], loaded[2], kept=4)
            say('model loaded')
        episodes = [Episode(ready[p]['name'], ready[p]['name'], seed=int(os.environ.get('SEED', 20000)) + p, keep_motion=True) for p in some]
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
            play(episodes, known, [(client, dict(info, slots=min(SLOTS, info['slots'])))], policy, renders, keep=True, most=MOST, silence=4 * 3600., more=lambda: not (H / 'rollouts_finish').exists())
        except Release as why:
            say('gives the memory back:', why)
            if (H / 'rollouts_go').exists() and not any((H / name).exists() for name in ('rollouts_off', 'guest_off', 'rollouts_over')):
                (H / 'rollouts_over').write_text(f'{why}\n')  # Memory was short: do not come back by itself.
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
    if os.environ.get('KEEP') != '1': client.finish()  # Ends the server.
    if renders:
        renders.close()
    rows = [json.loads(line) for line in (out / 'attempts.jsonl').read_text().splitlines()]
    for command in ('grasp', 'view', 'place', 'push'): say(command, {kind: f"{sum(bool(r['success']) for r in part)}/{len(part)}" for kind in ('whole', 'late', 'late beside') if (part := [r for r in rows if r['command'] == command and r['kind'] == kind])})
    say('ALL DONE,', len(rows), 'attempts', f'{(time.time() - began) / 60:.0f} min, at most {guest.peak:.1f} GB')


if __name__ == '__main__':
    choose(Path(sys.argv[2])) if sys.argv[1] == 'choose' else more(Path(sys.argv[2])) if sys.argv[1] == 'more' else play_all(Path(sys.argv[2]), Path(sys.argv[3]))
