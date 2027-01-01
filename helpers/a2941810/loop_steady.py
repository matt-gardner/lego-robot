"""Plays beside the lessons (Matt, Dec 31: "can you run play and SFT in parallel?"): a steady trickle in the trainer's own process instead of rounds in which the lessons stand still.

A second model object plays. Its learned weights ARE the running mean (the same memory, so it follows every step without a copy); the frozen ones are the trainer's own. Between the parts of a step
``pump`` takes in what the simulated robots have reached, has it rendered, and decides for all that are ready: one batch of the GPU. The robots stand still in simulated time meanwhile (episodes.py
counts ticks, not seconds), so a late plan changes nothing in a play; test_steady.py checks that.
A line of the curve for every ROUND_PLAYS finished plays. Settings: STEADY_SLOTS, STEADY_RENDERERS, ROUND_PLAYS, LOOP_TASKS (the shares)."""
from collections import Counter
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

import torch

import rollouts as r
from loop_play import Playing, Plays, kind_of, number
from so101.control_model.seen_command import Errors
from so101.rollout_policy import Episode, Known, Renders, play_steps
from so101.trajectory_data import load_trajectory


def second(loaded, learns, mean, weights):
    """``loaded`` once more, with the running mean in place of what is learned and the same memory for all the rest."""
    from rl_sft import ROOT, load_entity_checkpoint
    policy = loaded[0]
    player = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')[0]
    player.float().eval()
    own = dict(policy.named_parameters())
    for name, p in player.named_parameters():
        p.requires_grad_(False)
        p.data = mean[name] if name in mean else own[name].data
        assert p.shape == own[name].shape and p.dtype == own[name].dtype, name
    missing = learns.keys() - dict(player.named_parameters()).keys()
    assert not missing, ('learned, but not in the second model', sorted(missing)[:4])
    buffers = dict(policy.named_buffers())
    for name, b in player.named_buffers():
        assert name in buffers and torch.equal(b, buffers[name].to(b)), name
    player.model.box_to_base = policy.model.box_to_base
    torch.mps.empty_cache()
    return player, *loaded[1:]


class Steady(Plays):
    def __init__(self, loaded, learns, mean, out, server, engine_sha256, say, weights, **more):
        self.flying = {}  # Before the first look at the tasks.
        super().__init__(loaded, learns, mean, out, server, engine_sha256, say, **more)
        self.loaded = second(loaded, learns, mean, weights)
        self.policy = Playing(self.loaded, sizes=(4, 8, 16, 24))
        self.slots, self.whole = number('STEADY_SLOTS', 24), number('ROUND_PLAYS', 45)
        self.begun, self.known, self.steps, self.count, self.step, self.wait_until = Counter(), {}, None, 0, 0, 0.
        self.done, self.failed, self.since, self.spent, self.pumps, self.decided = [], 0, time.time(), 0., 0, 0
        self.round += 1

    def waiting_wanted(self, command, count):
        """Starts to have ready: besides those flying, one for every slot and some more."""
        return super().waiting_wanted(command, count) + sum(kind_of(self.rows[name]) == command for name in self.flying if name in self.rows)

    def source(self):
        """The next task: the kind that is furthest behind its share. None while OUT/DRAIN lies there: what flies ends beside the lessons, then the loop can be stopped without losing plays (coordinator, Jan 1 00:10Z)."""
        if (self.log.parent / 'DRAIN').exists():
            return None
        ready = {}
        for name, row in self.rows.items():
            if self.asked.get(name) == 'ready' and name not in self.flying:
                ready.setdefault(kind_of(row), name)  # The oldest of each kind.
        kinds = [kind for kind in self.many if kind in ready and self.many[kind]]
        if not kinds:
            return None
        kind = min(kinds, key=lambda kind: (self.begun[kind] + .5) / self.many[kind])
        name = ready[kind]
        level = (self.begun[kind] + .5) / self.many[kind]
        for other in self.many:  # A kind without any task left owes nothing: otherwise a new list of far ones was played in one go (Jan 1 07:15Z).
            if other not in kinds and self.many[other]:
                self.begun[other] = max(self.begun[other], level * self.many[other] - .5)
        self.begun[kind] += 1
        self.count += 1
        if name not in self.known:
            t = load_trajectory(self.recordings / 'trajectories' / self.rows[name]['trajectory'])
            self.known[name] = Known(t.folder, t.joint_limits)
        episode = Episode(f'r{self.round:04}-s{self.count:05}-{int(time.time())}', name, seed=self.rows[name].get('seed', 0) + 7, keep_motion=True)
        episode.step = self.step
        self.flying[name] = episode
        return episode

    def start(self):
        if self.renders is None:
            self.renders = Renders(number('STEADY_RENDERERS', 2), self.loaded[1], self.loaded[2], kept=6, errors=Errors())
            pipe, self.renders.done = self.renders.done, queue.Queue()  # A picture is larger than the pipe between the processes: unless somebody reads all the time, the renderer stands still until the next pump, and each robot got one decision a step (Jan 1 00:25Z).

            def read(pipe, here):
                while True:
                    try:
                        here.put(pipe.get())
                    except (EOFError, OSError):
                        return
            threading.Thread(target=read, args=(pipe, self.renders.done), daemon=True).start()
        self.client.empty()
        self.steps = play_steps([], self.known, [(self.client, dict(self.info, slots=min(self.info['slots'], self.slots)))], self.policy, self.renders, 0., keep=True, most=24, share=.3, hold=3., silence=1200., source=self.source)

    def pump(self, longest=6.):
        """Between two parts of a step. Never raises: the lessons go on without plays, and it is seen."""
        if time.time() < self.wait_until:
            return
        began, idle = time.time(), 0
        try:
            if self.steps is None:
                self.start()
            self.policy.policy.model.picture_features = None
            while idle < 2 and time.time() - began < longest:
                try:
                    decided = next(self.steps)
                except StopIteration:  # Nothing was ready to begin with.
                    self.steps, self.wait_until = None, time.time() + 30
                    break
                idle = 0 if decided else idle + 1
                self.decided += bool(decided)
            for name, episode in list(self.flying.items()):
                if episode.outcome is not None:
                    self.ended(name, episode)
        except Exception as error:
            self.say('PLAYS FAILED', repr(error)[:400])
            self.failed += 1
            self.steps, self.wait_until = None, time.time() + min(60 * 2 ** self.failed, 900)
            for name in self.flying:  # Played again later.
                self.errors[name] += 1
            self.flying.clear()
            try:
                self.renders and self.renders.close()
                self.client.empty()
            except Exception as other:
                self.say('PLAYS FAILED, and could not be cleared', repr(other)[:200])
            self.renders = None
        self.spent += time.time() - began
        self.pumps += 1

    def ended(self, name, episode):
        del self.flying[name]
        kind, step = kind_of(self.rows[name]), episode.step
        if number('KEEP_STATES', 0) and (self.server / 'states' / f'{episode.name}.states').exists():  # The planners begin from them instead of replaying (cde2c47a); 82 MB a play, so each goes after 45 minutes, when the planners skip its play anyway.
            self.rows[name]['states'] = f'states/{episode.name}.states'
            for old in (self.folder / 'plays/states').glob('*.states'):
                if time.time() - old.stat().st_mtime > 2700:
                    old.unlink()
        self.keep(episode, dict(name=f'{self.log.parent.name}, mean after step {step}', told={}), step)
        if name not in self.rows:
            self.known.pop(name, None)
        self.done.append((kind, episode.success, len(episode.decisions)))
        episode.decisions = []
        if sum(success is not None for _, success, _ in self.done) >= self.whole:
            self.line()

    def line(self):
        now, by = time.time(), {}
        for kind, success, _ in self.done:
            if success is not None:
                own = by.setdefault(kind, [0, 0])
                own[0] += bool(success)
                own[1] += 1
        row = dict(round=self.round, step=self.step, at=time.strftime('%FT%TZ', time.gmtime()), took_s=round(now - self.since, 1), plays=sum(n for _, n in by.values()), errors=sum(success is None for _, success, _ in self.done), success=by, beside_lessons=True,
                   in_pump_s=round(self.spent, 1), batches=self.decided, decisions=sum(n for *_, n in self.done), plays_an_hour=round(3600 * len(self.done) / (now - self.since)))
        if self.looking and self.looking.poll() is None:
            self.looking.wait(120)
        self.looking = subprocess.Popen(['nice', '-n', '5', sys.executable, '-W', 'ignore', str(Path(__file__).parent / 'loop_look.py'), str(self.folder / 'plays'), str(self.log), json.dumps(row)])
        self.say('PLAYED', json.dumps(row))
        self.done, self.since, self.spent, self.decided = [], now, 0., 0
        self.round += 1

    def close(self):
        """What is flying is given up; its tasks are played another time."""
        self.steps = None
        self.client.empty()
        if self.renders:
            self.renders.close()
            self.renders = None
        if self.looking:
            self.looking.wait(120)
