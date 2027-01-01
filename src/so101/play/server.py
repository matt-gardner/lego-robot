"""The play page's server: hands clicks to the physics, asks the model what to do next, and tells the page what happens.

Physics runs in a process of its own (``so101.play.table``). The model runs on another machine with a GPU and takes its
jobs from a shared folder, see ``so101.play.folder``. A job and its answer are messages as in so101.exchange.

This server checks nobody: it listens on its own machine, and ``so101.play.forward`` passes on what signed-in people ask.
There is one table: everybody who opens the page sees the same scene.
"""
from collections import deque
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import multiprocessing
from pathlib import Path
import random
import re
import secrets
import shutil
import threading
import time
import traceback
from urllib.parse import parse_qs, urlsplit

import numpy as np

from so101.play import notices
from so101.play.base import HERE, spot_from

PAGE = Path(__file__).with_name('page')
MODELS = dict(rl='Newest, hardly tested', best='Best tested')  # Which weights these are now, the model's side says: Worker.notes.
KINDS = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.svg': 'image/svg+xml', '.jpg': 'image/jpeg', '.png': 'image/png'}
AWAY = 45.  # Seconds without a word from the model's side after which it counts as absent. It asks every 20.
SILENCE = dict(waiting=1200., loading=90., busy=90.)  # The same after it said this: training goes first, or it has its hands full.
KEPT_PLAYS = 300
BIGGEST = 1 << 20  # Bytes of a request.
# LEGO's own common colours, without the pinks: that is how the page marks the told piece.
PALETTE = ('#c91a09', '#0055bf', '#f2cd37', '#237841', '#fe8a18', '#f4f4f4', '#6c6e68', '#a0a5a9', '#36aebf', '#582a12', '#bbe90b', '#5a93db', '#e4cd9e', '#1b2a34')


class Refused(ValueError):
    """Told to the person as it is."""


# --- physics process ------------------------------------------------------------------------------------------------

def physics(pipe, robot, wheels, interrupt):
    """Runs in a process of its own: do what the server asks of the table, one thing after another."""
    from so101 import arm_planner as planner
    from so101.demo_recorder import REALTIME_ENGINE, engine
    from so101.play import table as tables

    os.environ['LEGOPHYS_CONTACT_THREADS'] = '4'  # Read by the engine as it starts. The result is the same with any number.
    engine(REALTIME_ENGINE, wheels)
    table = tables.Table(tables.on_wide_table(planner.Arm(str(robot))))
    while True:
        try:
            name, args = pipe.recv()
        except EOFError:
            return
        try:
            if name == 'facts':
                answer = dict(limits=table.limits.tolist(), chain=tables.chain(table.arm), home=table.home.tolist(), opened=table.arm.opened, fovy=planner.camera_fovy(table.arm), reach=[*planner.REACH, planner.AZIMUTH])
            else:
                answer = table.plan(interrupt.is_set) if name == 'plan' else getattr(table, name)(*args)
            pipe.send(('done', answer))
        except tables.Refused as error:
            pipe.send(('refused', str(error)))
        except Exception as error:  # The table may be broken now, so the server starts another one.
            traceback.print_exc()
            pipe.send(('broken', f'{type(error).__name__}: {error}'))


class Physics:
    """The other end of the pipe. A dead process is reported once, as RuntimeError, and replaced at the next call."""

    def __init__(self, robot, wheels):
        """``robot``: the robot file. ``wheels``: where the physics engine's builds lie."""
        self.files, self.lock, self.process = (robot, wheels), threading.Lock(), None
        self.interrupt = multiprocessing.get_context('spawn').Event()  # Ends planning; everything else is done soon anyway.

    def __call__(self, name, *args):
        with self.lock:
            if self.process is not None and not self.process.is_alive():
                self.process = None  # The next one knows no pile, so whoever asks has to put it there again.
                raise RuntimeError('the physics process ended')
            if self.process is None:
                self._start()
            try:
                self.pipe.send((name, args))
                kind, answer = self.pipe.recv()
            except (EOFError, OSError):
                kind, answer = 'broken', 'the physics process ended'
            if kind == 'broken':
                self.process.kill()
                self.process = None
                raise RuntimeError(answer)
        if kind == 'refused':
            raise Refused(answer)
        return answer

    def _start(self):
        context = multiprocessing.get_context('spawn')
        self.pipe, theirs = context.Pipe()
        self.process = context.Process(target=physics, args=(theirs, *self.files, self.interrupt), daemon=True)
        self.process.start()
        theirs.close()


# --- the model's side -----------------------------------------------------------------------------------------------

def packed(info, arrays):
    stream = io.BytesIO()
    np.savez(stream, info=np.array(json.dumps(info)), **arrays)
    return stream.getvalue()


def unpacked(body):
    with np.load(io.BytesIO(body), allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    return json.loads(str(arrays.pop('info'))), arrays


class Worker:
    """The one job that waits for the model, and what is known about the process that runs it."""

    def __init__(self, clock=time.monotonic):
        self.clock, self.condition = clock, threading.Condition()
        self.job = self.answer = None
        self.seen, self.told, self.used = -1e9, dict(state='off'), clock()
        self.notes = {}  # What each choice of MODELS stands for at the moment, such as 'night-1, step 750'.

    def ask(self, info, arrays, going):
        """Offer a job and wait for its answer, None once ``going()`` is false. A newer job replaces one that waits.

        There is no time limit: the simulated robot stands still meanwhile, so a late answer is as good as a quick one,
        and the person can stop. Only the Gallery's hours end the wait, since they last too long.
        """
        ident = secrets.token_hex(8)
        with self.condition:
            self.job, self.answer = (ident, packed(dict(info, id=ident), arrays)), None
            self.condition.notify_all()
            try:
                while self.answer is None:
                    if self.job is None or self.job[0] != ident or not going():
                        return None
                    if (state := self.state())['state'] == 'gallery':
                        raise Refused(state['text'])
                    self.condition.wait(.25)
                answer = self.answer
            finally:
                if self.job is not None and self.job[0] == ident:
                    self.job = None
        if answer[0].get('error'):
            raise Refused(f"The model could not go on: {answer[0]['error']}")
        return answer

    def offer(self, wait):
        """``((id, message) or None, idle seconds)``. A job is offered until it is answered, so a lost one comes again."""
        with self.condition:
            open_job = lambda: self.job if self.answer is None else None
            deadline = self.clock() + wait
            while open_job() is None and self.clock() < deadline:
                self.condition.wait(min(1., max(.01, deadline - self.clock())))
            return open_job(), self.clock() - self.used

    def deliver(self, body):
        info, arrays = unpacked(body)
        with self.condition:
            self.seen = self.clock()
            if self.job is None or info.get('id') != self.job[0]:
                return False
            self.answer = info, arrays
            self.condition.notify_all()
            return True

    def tell(self, told):
        with self.condition:
            self.seen, self.told = self.clock(), {key: str(told[key])[:300] for key in ('state', 'text', 'until', 'model') if told.get(key)}
            if isinstance(models := told.get('models'), dict):
                self.notes = {key: str(models[key]['note'])[:80] for key in MODELS if isinstance(models.get(key), dict) and models[key].get('note')}
            self.condition.notify_all()

    def state(self):
        """What the page shows about the model: ``state``, ``text``, and whether a command can be ``usable`` now."""
        state = self.told.get('state', 'off')
        if self.clock() - self.seen > SILENCE.get(state, AWAY):
            state = 'away'
        until = self.told.get('until')
        text = dict(away='No model is connected at the moment, so commands cannot run. Everything else works.', off='The model loads when you first use it. That takes up to a minute.',
                    loading='The model is loading. This takes up to a minute.', ready='The model is ready.', busy='The model is working.',
                    waiting='The model is learning right now. Its answer can take some minutes; the robot simply waits.',
                    gallery=f"The graphics processor is busy with the Gallery or a test{f' until about {until}' if until else ''}, so the model cannot run now. Everything else works.").get(state)
        return dict(state=state, text=text or self.told.get('text', ''), usable=state not in ('away', 'gallery'),
                    models={key: f'{name} ({self.notes[key]})' if key in self.notes else name for key, name in MODELS.items()})


# --- the table and what happens on it -------------------------------------------------------------------------------

def rounded(rows):
    return np.round(np.asarray(rows, float), 5).tolist()


def memory(which):
    """What this container uses, in MB, file cache included; it shares its limit with the dashboard."""
    try:
        return int(Path(f'/sys/fs/cgroup/memory.{which}').read_text()) >> 20
    except (OSError, ValueError):
        return '?'


class Play:
    def __init__(self, piles, store, looks, physics, outbox=None):
        """``piles``: what so101.play.piles offers. ``store``: where attempts are kept. ``looks``: the robot's packed meshes. ``outbox``: where a message is left for each simulation that ends."""
        self.piles, self.store, self.looks_file, self.outbox = piles, Path(store), Path(looks), outbox and Path(outbox)
        self.physics, self.worker = physics, Worker()
        self.condition, self.acting = threading.Condition(), threading.Lock()
        self.events, self.count, self.life = deque(maxlen=6000), 0, secrets.token_hex(4)
        self.record = self.state = self.facts = self.runner = None
        self.stopping, self.pictures, self.meshes = False, {}, {}
        self.newest = None  # The latest picture, for a page that opens later; none once another pile is there.
        self.chosen = dict(command='grasp', target=None, goal=None, area=None, model='rl')
        self.looks, self.looking = 0, threading.Lock()

    # events

    def emit(self, kind, **what):
        with self.condition:
            self.count += 1
            self.events.append(dict(what, n=self.count, kind=kind))
            self.condition.notify_all()

    def since(self, number, wait):
        deadline = time.monotonic() + wait
        with self.condition:
            while self.count <= number and (left := deadline - time.monotonic()) > 0:
                self.condition.wait(left)
            if number > self.count or self.events and self.events[0]['n'] > number + 1:
                return None  # The page has missed something, or the server is a new one.
            return [event for event in self.events if event['n'] > number]

    # setting up

    def everything(self):
        """All the page needs when it opens."""
        if self.facts is None:
            self.facts = self.physics('facts')
        with self.condition:
            return dict(life=self.life, count=self.count, facts=self.facts, scene=self.scene(), state=self.state, chosen=self.chosen, picture=self.newest, worker=self.worker.state())

    def scene(self):
        record = self.record
        return record and dict(pile=record['pile'], parts=record['parts'], names=record['names'], base=self.state['base'], colors=record['colors'])

    def act(self, name, body):
        """One click of the person. Returns what the page shows at once; the rest comes as events."""
        self.worker.used = self.worker.clock()
        if name == 'stop':
            self.stopping = True
            self.physics.interrupt.set()
            return {}
        with self.acting:
            if self.runner is not None and self.runner.is_alive():
                raise Refused('The robot is still moving. Stop it first.')
            try:
                return getattr(self, f'do_{name}')(body)
            except RuntimeError as error:
                self._broken(error)
                raise Refused('The simulator had to start again. The pile is back at its beginning.') from None

    def _broken(self, error):
        print(f'physics: {error}', flush=True)
        if self.record is not None:
            self._show(self._load(self.record))

    def _load(self, record):
        return self.physics('load', dict(parts=[record['raw'][checksum] for checksum in record['parts']], poses=record['poses'], walls=[]))  # An open table, whatever stood round the pile in its recording.

    def _show(self, state, **more):
        before, self.state = self.state, state
        if before and before['base'] != state['base']:  # The spot stays where it is on the table, which is elsewhere for the robot.
            if self.chosen['goal']:
                self.chosen = dict(self.chosen, goal=spot_from(state['base'], before['base'], self.chosen['goal']))
            more = dict(chosen=self.chosen) | more
        self.emit('state', state=self._short(state), **more)
        return {}

    @staticmethod
    def _short(state):
        return dict(state, arm=rounded(state['arm']), bodies=rounded(state['bodies']))

    def do_pile(self, body):
        name = body.get('pile')
        if name is None:
            few, most = (int(body.get(key, end)) for key, end in (('fewest', 0), ('most', 10 ** 6)))
            fitting = [row for row in self.piles.rows() if few <= row['pieces'] <= most and (not self.record or row['pile'] != self.record['pile'])]
            if not fitting:
                raise Refused('There is no pile with that many pieces.')
            good = [row for row in fitting if row['reach'] >= min(6, max(other['reach'] for other in fitting))]
            name = random.choice(good)['pile']
        if not self.piles.offers(name):
            raise Refused('There is no such pile.')
        record = dict(self.piles.record(name))
        colours = random.Random(name)
        record['colors'] = [colours.choice(PALETTE) for _ in record['parts']]
        state = self._load(record)
        self.record, self.newest, self.state = record, None, state
        self.chosen = dict(self.chosen, target=None, goal=None)
        self._show(state, scene=self.scene(), chosen=self.chosen)
        self.look()
        return {}

    def do_choose(self, body):
        """The command, piece and spot as chosen so far. The page asks what speaks against the spot."""
        command, target, goal, model = body.get('command'), body.get('target'), body.get('goal'), body.get('model')
        if command not in ('grasp', 'place', 'push', 'view') or model not in MODELS:
            raise Refused('Choose a command.')
        target = target if isinstance(target, int) and self.record and 0 <= target < len(self.record['parts']) else None
        goal = [float(goal[0]), float(goal[1])] if isinstance(goal, list) and len(goal) == 2 else None
        area = float(body['area']) if isinstance(body.get('area'), (int, float)) and body['area'] > 0 else None  # The radius of a larger target.
        before, self.chosen = self.chosen, dict(command=command, target=target, goal=goal, area=area, model=model)
        if before['target'] != target or before['model'] != model or before['command'] != command:
            self.look()
        notes = self.physics('goal_notes', command, target, goal, area) if target is not None and goal is not None and command in ('place', 'push') else []
        return dict(notes=notes)

    def do_check(self, body):
        if 'position' in body:
            return self.physics('reach', body['joints'], body['position'])
        return self.physics('check', body['joints'])

    def do_move(self, body):
        self._show(self.physics('move', body['joints'], bool(body.get('jaw_set'))))
        self.look()
        return {}

    def do_put(self, body):
        """The person dropped a piece somewhere. It falls while the page looks on, for in a big pile that takes a while."""
        self.looks += 1
        self.state, self.stopping = self.physics('put', body.get('piece'), body.get('pose')), False
        self.emit('begin', state=self._short(self.state), falls=True)
        self.runner = threading.Thread(target=self._fall, daemon=True)
        self.runner.start()
        return {}

    def _fall(self):
        bodies = np.array(self.state['bodies'], float)
        try:
            while self.state['running']:
                self.state = self.physics('fall', self.stopping)
                now = np.asarray(self.state['bodies'], float)
                moved = np.flatnonzero(np.abs(now - bodies).max(1) > 2e-5)
                bodies[moved] = now[moved]
                self.emit('frame', t=round(self.state['time'], 4), arm=rounded(self.state['arm']), moved={int(i): rounded(now[i]) for i in moved})
        except Exception as error:
            traceback.print_exc()
            self._broken(error)
        self.emit('ended', state=self._short(self.state), falls=True)
        self.look()

    def do_stand(self, body):
        """The person put the robot somewhere else. The target spot stays where it is on the table."""
        self._show(self.physics('stand', body.get('base')))
        self.look()
        return {}

    def do_rest(self, body):
        self._show(self.physics('rest'))
        self.look()
        return {}

    def do_reset(self, body):
        self._show(self.physics('reset'), reset=True)
        self.look()
        return {}

    def do_restore(self, body):
        self._show(self.physics('restore_pile'), reset=True)
        self.look()
        return {}

    # running

    def do_run(self, body):
        """Let the model carry out the command, or with ``planner`` the program that made its training examples."""
        if self.record is None:
            raise Refused('Choose a pile first.')
        chosen, planned = self.chosen, bool(body.get('planner'))
        worker = self.worker.state()
        if not worker['usable'] and not planned:
            raise Refused(worker['text'])
        self.looks += 1  # A picture still being made for the page is not wanted any more.
        if body.get('again'):
            state = self.physics('again')
        else:
            state = self.physics('begin', chosen['command'], chosen['target'], chosen['goal'], None, chosen['area'])
        self.state, self.stopping, self.newest = state, False, None
        self.physics.interrupt.clear()
        model = 'planner' if planned else chosen['model']
        play = f"{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{secrets.token_hex(2)}"
        self.emit('begin', play=play, state=self._short(state), model=model)
        self.runner = threading.Thread(target=self._run, args=(play, model), daemon=True)
        self.runner.start()
        return dict(play=play)

    def _job(self, info, model):
        record = self.record
        return dict(info, model=model, pile=record['pile'], pile_sha256=record['pile_sha256'], recording=record['recording'], static_boxes=[])

    def _run(self, play, model):
        """One attempt: ask the model, run its half second frame by frame, and so on until the verdict."""
        seed, pictures, bodies, state = secrets.randbelow(2 ** 31), [], np.asarray(self.state['bodies'], float), self.state
        going, ended, trouble, timing, seen = lambda: not self.stopping, None, None, [], []

        def decide(info, arrays):
            """The model's answer. A model that was loaded anew has forgotten this attempt, so it is then told all of it again."""
            job = self._job(dict(info, kind='act', episode=play, seed=seed), model)
            answer = self.worker.ask(job, arrays, going)
            if answer is not None and answer[0].get('restart') and not info['first']:
                whole = {key: np.concatenate([part[key] for part in seen]) for key in arrays if key.startswith('since_')}
                answer = self.worker.ask(dict(job, first=True), arrays | whole, going)
            if answer is not None and answer[0].get('restart'):
                raise Refused('The model lost track of this attempt.')
            return answer

        def shown(state):
            """Tell the page of one more frame. Returns the verdict once there is one."""
            now = np.asarray(state['bodies'], float)
            moved = np.flatnonzero(np.abs(now - bodies).max(1) > 2e-5)
            bodies[moved] = now[moved]
            self.state = state
            self.emit('frame', t=round(state['time'], 4), arm=rounded(state['arm']), moved={int(i): rounded(now[i]) for i in moved}, now=state['now'], held=state['held'])
            return state.get('ended')

        try:
            if model == 'planner':
                began = time.monotonic()
                self._plan(state['time'])
                timing.append((time.monotonic() - began, 0.))
                began = time.monotonic()
                while ended is None and not self.stopping:
                    ended = shown(self.physics('follow'))
                timing.append((0., time.monotonic() - began))
            while ended is None and not self.stopping:
                info, arrays = self.physics('observation')
                seen.append(arrays)
                self.emit('thinking', t=state['time'])
                began = time.monotonic()
                answer = decide(info, arrays)
                if answer is None:
                    break
                thought = time.monotonic() - began
                targets = np.asarray(answer[1].get('targets'), float)
                if targets.ndim != 2 or targets.shape[1] != 6 or not 2 <= len(targets) <= 50 or not np.isfinite(targets).all():
                    raise Refused('The model sent something that is not a motion.')
                self._colours(answer[1])
                if picture := self._picture(answer[1], play, state['time']):
                    pictures.append(picture)
                began = time.monotonic()
                for k in range(len(targets) - 1):
                    state = self.physics('step', targets[k:k + 2])
                    ended = shown(state)
                    if ended is not None or self.stopping:
                        break
                timing.append((thought, time.monotonic() - began))
                if self.stopping:
                    break
        except Refused as error:
            trouble = str(error)
        except Exception as error:
            traceback.print_exc()
            trouble = 'The simulator broke off this attempt. This says nothing about the model.'
            self._broken(error)
            self.emit('ended', play=play, error=trouble, state=self._short(self.state))
            self._tell(play, model, None, trouble)
            return
        state = self.state  # The last frame shown. A page opened later is told this one, and must not find the try still running.
        try:
            if ended is None:
                state = self.physics('stop')
                ended = state['ended']
            self.state = state
            if trouble:
                ended = None
            else:
                self._keep(play, model, ended, pictures, timing)
        except Exception:
            traceback.print_exc()
        self.emit('ended', play=play, ended=ended, error=trouble, state=self._short(state))
        self._tell(play, model, ended, trouble)
        if model == 'planner':
            self.look()  # Nobody has asked for a picture of this scene yet.
        print(f"{play}: {ended['command'] if ended else 'broken off'}, {len(self.record['parts'])} pieces, app memory now and at most {memory('current')}, {memory('peak')} MB", flush=True)

    def _tell(self, play, model, ended, trouble):
        """Leave a message about this simulation for the session that looks after the page."""
        if self.outbox is None:
            return
        try:
            what = ended or self.chosen
            notices.leave(self.outbox, play, notices.told(play, model, self.worker.told.get('model'), self.record['pile'], what['command'], what['target'], self.record['names'][what['target']], ended, trouble))
        except Exception:  # The page matters more than the message.
            traceback.print_exc()

    def _plan(self, t):
        """Have the planner look for a way, and tell the page how many it has tried."""
        told = dict(tried=0, done=False)
        while not told['done']:
            self.emit('thinking', t=t, tried=told['tried'])
            told = self.physics('plan')
        if not told['found'] and not self.stopping:
            why = (told['why'] or 'nothing fits').removeprefix('no plan: ')
            raise Refused(f"The planner tried {told['tried']} ways and none worked. The last problem: {why}." if told['tried'] > 1 else f'The planner sees no way to do this: {why}.')

    def look(self):
        """Ask for the camera picture of the scene as it stands, in the background; nothing waits for it."""
        self.looks += 1
        if self.record is not None and self.worker.state()['usable']:
            threading.Thread(target=self._look, args=(self.looks,), daemon=True).start()

    def _look(self, number):
        with self.looking:
            if number != self.looks:
                return
            try:
                chosen = self.chosen
                info, arrays = self.physics('still')
                goal = chosen['goal'] if chosen['command'] in ('place', 'push') else None
                arrays['since_piece'] = arrays['body_poses'][:, chosen['target'] or 0]
                job = self._job(dict(info, kind='look', episode=f'look-{number}', seed=0, command=chosen['command'], target=chosen['target'] or 0, goal=goal or ([.2, 0.] if chosen['command'] in ('place', 'push') else None)), chosen['model'])
                answer = self.worker.ask(job, arrays, lambda: number == self.looks)
                if answer is not None and number == self.looks:
                    if chosen['target'] is None:
                        answer[1].pop('mask', None)
                    self._colours(answer[1])
                    self._picture(answer[1], 'look', 0.)
            except (Refused, RuntimeError) as error:
                print(f'no picture: {error}', flush=True)

    def _colours(self, arrays):
        """The renderer knows which colour each piece has in the model's pictures; show the same ones."""
        colours = arrays.get('colors')
        if colours is not None and np.shape(colours) == (len(self.record['parts']), 3):
            values = np.clip(np.rint(np.asarray(colours, float) * (255 if np.asarray(colours).dtype.kind == 'f' else 1)), 0, 255).astype(int)
            wanted = ['#%02x%02x%02x' % tuple(row) for row in values]
            if wanted != self.record['colors']:
                self.record['colors'] = wanted
                self.emit('colors', colors=wanted)

    def _picture(self, arrays, play, t):
        """Keep the picture the model saw and tell the page. Returns its name."""
        image = next((value for key, value in arrays.items() if key.startswith('image')), None)
        if image is None:
            return None
        name = f'{play}-{secrets.token_hex(3)}'
        files = dict(picture=as_jpeg(image))
        if (mask := arrays.get('mask')) is not None:
            files['mask'] = as_overlay(mask)
        self.pictures[name] = files
        while len(self.pictures) > 150:  # Those of the attempt on show; older ones are in the store.
            self.pictures.pop(next(iter(self.pictures)))
        self.emit('picture', name=name, t=round(t, 4), mask='mask' in files, look=play == 'look')
        self.newest = dict(name=name, t=round(t, 4), mask='mask' in files)
        return self.newest

    # kept attempts

    def _keep(self, play, model, ended, pictures, timing):
        motion = self.physics('motion')
        folder = self.store / f'.{play}'
        folder.mkdir(parents=True)
        np.savez_compressed(folder / 'motion.npz', **motion)
        for picture in pictures:
            for kind, content in self.pictures.get(picture['name'], {}).items():
                (folder / f"{picture['name']}.{kind}").write_bytes(content)
        (folder / 'play.json').write_text(json.dumps(dict(
            play=play, at=time.time(), pile=self.record['pile'], recording=self.record['recording'], colors=self.record['colors'], model=model, weights=None if model == 'planner' else self.worker.told.get('model'), ended=ended, pictures=pictures, base=list(self.state['base']),
            first=self._first(motion, ended), seconds=dict(thinking=[round(a, 3) for a, _ in timing], physics=[round(b, 3) for _, b in timing]))))
        folder.rename(self.store / play)
        for old in sorted(path for path in self.store.iterdir() if path.name[0] != '.')[:-KEPT_PLAYS]:
            shutil.rmtree(old)

    def _first(self, motion, ended):
        """The recorder's observation at which the command began."""
        return max(0, len(motion['time_s']) - 1 - round(self.state['time'] * 30))

    def plays(self):
        rows = []
        for path in sorted(self.store.glob('*/play.json'), reverse=True)[:60]:
            doc = json.loads(path.read_bytes())
            rows.append(dict(play=doc['play'], at=doc['at'], pile=doc['pile'], model=doc['model'], weights=doc.get('weights'), command=doc['ended']['command'], success=doc['ended']['success'], reason=doc['ended']['reason']))
        return rows

    def replay(self, play):
        folder = self.store / play
        if not (folder / 'play.json').exists():
            raise Refused('This attempt is not kept any more.')
        doc = json.loads((folder / 'play.json').read_bytes())
        record = self.piles.record(doc['pile'])
        with np.load(folder / 'motion.npz') as motion:
            time_s, arm, bodies = (motion[key][doc['first']:] for key in ('time_s', 'arm_poses_xyz_wxyz', 'body_poses_xyz_wxyz'))
        frames, last = [], bodies[0]
        for k in range(len(time_s)):
            moved = np.flatnonzero(np.abs(bodies[k] - last).max(1) > 2e-5)
            last = last.copy()
            last[moved] = bodies[k][moved]
            frames.append(dict(t=round(float(time_s[k] - time_s[0]), 4), arm=rounded(arm[k]), moved={int(i): rounded(bodies[k][i]) for i in moved}))
        return dict(doc, scene=dict(pile=doc['pile'], parts=record['parts'], names=record['names'], base=doc.get('base', HERE), colors=doc['colors']), bodies=rounded(bodies[0]), frames=frames)

    def picture(self, name, kind):
        if name in self.pictures:
            return self.pictures[name].get(kind)
        path = self.store / name.rsplit('-', 1)[0] / f'{name}.{kind}'
        return path.read_bytes() if path.exists() else None

    def mesh(self, pile):
        """Meshes of a pile's parts, packed and compressed."""
        if pile not in self.meshes:
            if pile not in self.piles.all:
                raise Refused('There is no such pile.')
            from so101.play.meshes import parts_message

            message = parts_message(self.piles.record(pile)['raw'])
            while len(self.meshes) > 4:
                self.meshes.pop(next(iter(self.meshes)))
            self.meshes[pile] = gzip.compress(message, 5)
        return self.meshes[pile]

    def robot(self):
        if 'robot' not in self.meshes:
            return self.meshes.setdefault('robot', gzip.compress(self.looks_file.read_bytes(), 6))
        return self.meshes['robot']


def as_jpeg(image):
    """JPEG bytes of ``image``, height x width x 3 in RGB, or bytes that already are an encoded picture."""
    import cv2

    image = np.asarray(image)
    if image.ndim == 1 and image.dtype == np.uint8:
        return image.tobytes()
    if image.dtype != np.uint8:
        image = np.clip(np.rint(image * 255.), 0, 255).astype(np.uint8)
    return cv2.imencode('.jpg', image[..., 2::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def as_overlay(mask):
    """A see-through PNG to lay over the camera picture: tinted where the model believes the piece is, with a clear edge."""
    import cv2

    mask = np.asarray(mask, np.float32)
    if mask.max(initial=0.) > 1.5:
        mask = mask / 255.
    inside = cv2.resize(mask, (640, 480), interpolation=cv2.INTER_LINEAR) >= .5
    near = cv2.dilate(inside.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    picture = np.zeros((480, 640, 4), np.uint8)
    picture[inside] = 200, 60, 255, 95  # Blue, green, red, opacity.
    picture[near & ~inside] = 200, 60, 255, 255
    return cv2.imencode('.png', picture)[1].tobytes()


# --- HTTP -----------------------------------------------------------------------------------------------------------

def handler(play):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *_):
            pass

        def reply(self, body=b'', kind='application/json', status=200, cache='no-store', **headers):
            self.send_response(status)
            if status != 204:
                self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', cache)
            self.send_header('X-Content-Type-Options', 'nosniff')
            for name, value in headers.items():
                self.send_header(name.replace('_', '-'), value)
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(body)

        def json(self, value, status=200):
            body = json.dumps(value, separators=(',', ':')).encode()
            if len(body) > 4000 and 'gzip' in self.headers.get('Accept-Encoding', ''):
                return self.reply(gzip.compress(body, 4), status=status, Content_Encoding='gzip')
            return self.reply(body, status=status)

        def body(self):
            length = int(self.headers.get('Content-Length', 0))
            if not 0 <= length <= BIGGEST:
                raise Refused('too large')
            return self.rfile.read(length)

        def answer(self, serve):
            url = urlsplit(self.path)
            query = {key: values[-1] for key, values in parse_qs(url.query).items()}
            try:
                serve(url.path.strip('/'), query)
            except Refused as error:
                self.json(dict(refused=str(error)), 409)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            except Exception as error:
                traceback.print_exc()
                self.json(dict(refused=f'Something went wrong: {type(error).__name__}'), 500)

        def do_GET(self):
            self.answer(self.get)

        do_HEAD = do_GET

        def do_POST(self):
            self.answer(self.post)

        def get(self, path, query):
            if path == 'healthz':
                return self.json(dict(ok=True))
            if path == 'api/all':
                return self.json(play.everything())
            if path == 'api/events':
                if query.get('life') != play.life:
                    return self.json(dict(lost=True))
                events = play.since(int(query['since']), min(20., float(query.get('wait', 15))))
                return self.json(dict(lost=True) if events is None else dict(events=events, worker=play.worker.state()))
            if path == 'api/meshes':
                return self.reply(play.mesh(query.get('pile')), 'application/octet-stream', cache='private, max-age=86400', Content_Encoding='gzip')
            if path == 'api/robot':
                return self.reply(play.robot(), 'application/octet-stream', cache='private, max-age=3600', Content_Encoding='gzip')
            if path == 'api/plays':
                return self.json(play.plays())
            if found := re.fullmatch(r'api/plays/([0-9]{8}-[0-9]{6}-[0-9a-f]{4})', path):
                return self.json(play.replay(found[1]))
            if found := re.fullmatch(r'api/picture/([a-z0-9-]+)\.(picture|mask)', path):
                content = play.picture(found[1], found[2])
                if content is None:
                    return self.reply(status=404)
                return self.reply(content, KINDS['.jpg' if found[2] == 'picture' else '.png'], cache='private, max-age=86400')
            file = (PAGE / (path or 'index.html')).resolve()
            if not file.is_relative_to(PAGE.resolve()) or not file.is_file() or file.suffix not in KINDS:
                return self.reply(b'Not found', 'text/plain', 404)
            return self.reply(file.read_bytes(), KINDS[file.suffix], cache='no-cache')

        def post(self, path, query):
            body = self.body()
            # Another site cannot send JSON here from the person's browser without being asked first.
            if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                return self.json(dict(refused='expected JSON'), 415)
            name = path.removeprefix('api/')
            if path == name or name not in ('pile', 'choose', 'check', 'move', 'put', 'stand', 'rest', 'reset', 'restore', 'run', 'stop'):
                return self.json(dict(refused='There is no such action.'), 404)
            return self.json(play.act(name, json.loads(body or b'{}')))

    return Handler


def make_server(play, host='127.0.0.1', port=8091):
    server = ThreadingHTTPServer((host, port), handler(play))
    server.daemon_threads = True
    return server
