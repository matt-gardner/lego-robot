"""Many episodes at once with one policy: render workers build the inputs, the GPU decides for every slot that is ready.

``Renders`` holds worker processes. Each keeps the worlds it was given, so a world always returns to a worker that has
its pile loaded. ``BatchPolicy`` turns ready inputs into joint targets, with exploration noise or without.
``play`` runs a list of episodes on episode servers and returns what each did. Slots never wait for one another.
"""
from collections import OrderedDict
from dataclasses import dataclass, field
import multiprocessing
import os
import queue
import time
import traceback

import numpy as np

from so101.trajectory_data import decode_actions, decode_joints, encode_joints

ROWS = 16  # Rows of a chunk that are sent: the first for now, so 15 frames run, half a second.
KEPT_WORLDS = 12  # In each render worker, or as many as running episodes need. New episodes nearly always bring new piles.
HUNG_S, HUNG_FIRST_S, MOST_REPLACED = 90., 240., 3  # Seconds without an answer after which a render worker that owes one is replaced; the first takes longer, it loads everything.
STILL_S = 180.  # Seconds without anything at all after which the log says who owes an answer.
NEEDED = ('images', 'history_state', 'history_action', 'actions', 'entity_box', 'entity_visibility', 'entity_depth_m', 'entity_depth_valid',
          'entity_camera_position', 'entity_mask', 'task', 'roles')


class World:
    """One recording's pile and command, shown in whatever state it is told. Lives in a render worker."""

    def __init__(self, folder, config, normalization, renderer, errors=None, open_table=None):
        """``open_table``: the walls sink under the table, as on the simulator's page. None: as OPEN_TABLE_PLAY says."""
        from so101.control_model.live_policy import LivePolicy
        from so101.control_model.seen_command import Errors
        from so101.trajectory_data import load_trajectory

        shown = load_trajectory(folder)
        if os.environ.get('OPEN_TABLE_PLAY') == '1' if open_table is None else open_table:
            shown.doc = {**shown.doc, "static_boxes": [[[box[0][0], box[0][1], box[0][2] - 5.], *box[1:]] for box in shown.static_boxes]}
        self.view = LivePolicy((None, config, normalization), shown, renderer=renderer, errors=errors or Errors())
        self.provider = self.view.dataset.wrist_rgb_provider
        self.provider.queue_uint8 = True
        self.pile = self.view.live.doc['pile_sha256']

    def keep(self, piles):
        """Have the renderer, which all worlds of a process share, hold exactly these piles ready. False if it does not exist yet."""
        if self.provider.scene is None:
            return False
        renderer = self.provider.scene.renderer
        renderer.keep_piles = len(piles)
        for key in [key for key in renderer.kept if key[0] not in piles]:
            del renderer.kept[key]
        return True

    def look(self, frame, seed, joints, previous_applied, arm_poses, body_poses, belief=None, attempt=None):
        """The model's inputs for this moment. ``frame`` only picks the renderer's noise, as in training.

        For a policy with a seen command also ``belief``, the robot's own after everything it has observed, and ``attempt``, from which the
        episode's fixed errors follow. Only the newest state is known here, so a box is never older than that."""
        view = self.view
        if view.belief is not None:
            if belief is None:
                raise ValueError('a policy with a seen command needs what the robot knows by now')
            self.provider.__dict__.update(belief=belief, attempt=attempt)
        view.live.channels = dict(body_poses_xyz_wxyz=np.asarray(body_poses)[-1:], arm_poses_xyz_wxyz=np.asarray(arm_poses)[-1:])
        view.rows, view.seed, view.calls = [], seed, 0
        for state, applied in zip(encode_joints(joints, view.limits), encode_joints(previous_applied, view.limits), strict=True):
            view.rows.append(dict(source_frame=0, tick=0, elapsed=0., phase='', command_roles=list(view.roles), state=state.tolist(), action=state.tolist(),
                                  prior_valid=True, previous_applied=applied.tolist()))
        self.provider.noise_frame = frame
        sample = view.sample()
        return {key: value.numpy() if hasattr(value, 'numpy') else value for key, value in sample.items() if key in NEEDED}


class Worlds:
    """The worlds one render worker has open: the last ``kept`` it showed, and always those of running episodes, however many."""

    def __init__(self, make, kept=KEPT_WORLDS):
        self.make, self.kept, self.open, self.seen, self.loads, self.reloads = make, kept, OrderedDict(), set(), 0, 0

    def get(self, folder, running):
        if folder not in self.open:
            self.open[folder] = self.make(folder)
            self.loads, self.reloads = self.loads + 1, self.reloads + (folder in self.seen)
            self.seen.add(folder)
        self.open.move_to_end(folder)
        idle = [name for name in self.open if name != folder and name not in running]
        for name in idle[:max(len(self.open) - self.kept, 0)]:
            del self.open[name]
        piles = {world.pile for world in self.open.values()}
        any(world.keep(piles) for world in self.open.values())
        return self.open[folder]


def _render(number, jobs, done, config, normalization, renderer, kept, errors=None, open_table=None):
    worlds = Worlds(lambda folder: World(folder, config, normalization, renderer, errors, open_table), kept)
    while (job := jobs.get()) is not None:
        key, folder, look, running = job
        began = time.perf_counter()
        try:
            found = worlds.get(folder, running).look(**look)
        except Exception:
            found = traceback.format_exc()
        done.put((key, found, time.perf_counter() - began, (number, worlds.loads, worlds.reloads, len(worlds.open))))


class Renders:
    def __init__(self, workers, config, normalization, renderer=None, kept=KEPT_WORLDS, errors=None, open_table=None):
        """``errors``: ``seen_command.Errors`` of what a policy with a seen command is told; none without it. ``open_table`` as in ``World``."""
        self.errors = errors if getattr(config, 'seen_command', False) else None
        self.tells = getattr(config, 'seen_command', False)
        self.context = multiprocessing.get_context('spawn')
        self.done, self.jobs, self.home = self.context.Queue(), [None] * workers, {}
        self.busy, self.pending = 0., 0
        self.shows, self.counts, self.reported = {}, {}, (0, 0)  # What each slot shows now; what each worker said about its worlds.
        self.open, self.asked, self.replaced = {}, 0, 0  # {key: (number of the request, worker, its job)} of what is not rendered yet.
        self.last, self.answered, self.looked = [0.] * workers, set(), time.perf_counter()
        self.about, self.processes = (self.done, config, normalization, dict(keep_piles=kept, **(renderer or {})), kept, errors, open_table), [None] * workers
        for number in range(workers):
            self._start(number)

    def _start(self, number):
        self.jobs[number], self.last[number] = self.context.Queue(), time.perf_counter()
        self.answered.discard(number)
        self.processes[number] = self.context.Process(target=_render, args=(number, self.jobs[number], *self.about), daemon=True)
        self.processes[number].start()

    def ask(self, key, folder, look):
        folder = str(folder)
        if folder not in self.home:  # The worker with the fewest worlds.
            self.home[folder] = int(np.bincount(list(self.home.values()), minlength=len(self.jobs)).argmin()) if self.home else 0
        self.pending += 1
        self.shows[key], home = folder, self.home[folder]
        if not any(worker == home for _, worker, _ in self.open.values()):  # It had nothing to do until now.
            self.last[home] = time.perf_counter()
        self.asked += 1
        job = folder, look, {shown for shown in self.shows.values() if self.home[shown] == home}
        self.open[key] = self.asked, home, job
        self.jobs[home].put(((key, self.asked), *job))

    def owing(self):
        """``{worker: how many pictures are still asked of it}``"""
        workers = [worker for _, worker, _ in self.open.values()]
        return {worker: workers.count(worker) for worker in sorted(set(workers))}

    def _replace_hung(self):
        """A worker can hang in the graphics driver for good (grpo-2, Jan 2 2027: every try of its piles stood still). Then a new one gets all it still owes, so nothing is lost."""
        now = time.perf_counter()
        if now - self.looked > 10:  # The caller was busy elsewhere; what the workers did meanwhile is only seen from now on.
            self.last = [now] * len(self.last)
        self.looked = now
        for number in self.owing():
            silent = now - self.last[number]
            if silent < (HUNG_S if number in self.answered else HUNG_FIRST_S):
                continue
            self.replaced += 1
            if self.replaced > MOST_REPLACED:
                raise RuntimeError(f'render workers hang again and again: {self.replaced} times')
            owed = {key: (asked, job) for key, (asked, worker, job) in self.open.items() if worker == number}
            print(time.strftime('%T'), f'RENDER WORKER {number} HUNG: no answer for {silent:.0f} s, {len(owed)} pictures open. A new one makes them.', flush=True)
            self.processes[number].kill()
            self.processes[number].join(10)
            self._start(number)
            for key, (asked, job) in owed.items():
                self.jobs[number].put(((key, asked), *job))

    def report(self):
        """For the log: the workers' memory now, the piles each has open, and how many were loaded since the last report, the first time or again."""
        from so101.control_model.dense_render_memory import footprint

        loads, again = (sum(count[i] for count in self.counts.values()) for i in (0, 1))
        found = dict(render_workers_gb=[round(footprint(process.pid) / 1e9, 2) for process in self.processes], render_piles_open=[self.counts[number][2] for number in sorted(self.counts)],
                     render_piles_loaded=loads - self.reported[0], render_piles_reloaded=again - self.reported[1])
        self.reported = loads, again
        return found

    def ready(self, wait=0.):
        """``(key, sample)`` of everything rendered, waiting up to ``wait`` seconds for the first."""
        found = []
        try:
            found.append(self.done.get(timeout=wait) if wait else self.done.get_nowait())
            while True:
                found.append(self.done.get_nowait())
        except queue.Empty:
            if not all(process.is_alive() for process in self.processes):
                raise RuntimeError('a render worker died') from None
        answers = []
        for (key, asked), sample, spent, (number, *counts) in found:
            self.counts[number], self.last[number] = counts, time.perf_counter()
            self.answered.add(number)
            self.busy += spent
            if self.open.get(key, (None,))[0] != asked:  # Made twice: by a worker that was replaced and by the new one.
                continue
            del self.open[key]
            self.pending -= 1
            if isinstance(sample, str):
                raise RuntimeError(f'rendering failed for {key}:\n{sample}')
            answers.append((key, sample))
        self._replace_hung()
        return answers

    def close(self):
        for jobs in self.jobs:
            jobs.put(None)
        for process in self.processes:
            process.join(10)
            process.terminate()


class BatchPolicy:
    def __init__(self, loaded, device='mps', sizes=(8, 16, 24, 32)):
        self.policy, self.config, self.normalization = loaded
        self.device, self.sizes, self.calls = device, sizes, 0

    def observation(self, samples):
        """The model's inputs for these samples, prepared by the training code itself."""
        import torch
        from torch.utils.data import default_collate

        from so101.train_entity_sim import supervised_batch_losses

        batch = default_collate([dict(sample, images=torch.from_numpy(np.asarray(sample['images']))) for sample in samples])
        batch['images'] = batch['images'].to(self.device).float() / 255
        with torch.no_grad():
            return supervised_batch_losses(self.policy, batch, self.config, self.device, 'blind', False, 1., 1., 1., .1, micro_batch_size=2, inputs_only=True)

    def decide(self, samples, seeds, noise_scale=0.):
        """``_decide``, tried again if the graphics memory runs out, which can also show as numbers that are not finite."""
        from so101.control_model.rl_update import tidy

        for wait in (5, 20, 60, 180, None):
            try:
                chunks, path = self._decide(samples, seeds, noise_scale)
                if np.isfinite(chunks).all():
                    return chunks, path
                error = 'actions that are not finite'
            except RuntimeError as problem:
                if 'memory' not in str(problem).lower():
                    raise
                error = str(problem)[:200]
            if wait is None:
                raise RuntimeError(f'no actions after five tries: {error}')
            print(f'deciding failed, again in {wait} s: {error}', flush=True)
            tidy(0)
            time.sleep(wait)

    def _decide(self, samples, seeds, noise_scale):
        """Normalized action chunks ``[rows, 50, 6]`` and, with noise, the ``Path`` that led to them.

        Batches are filled up to one of ``sizes`` with repeated rows, whose results are dropped. On the Mac's GPU every new
        batch size takes memory that is not given back.
        """
        import torch

        from so101.control_model.rl_update import sample_path, tidy

        self.calls = self.calls + 1
        if self.calls % 8 == 0:
            tidy(0)
        else:
            tidy()
        real = len(samples)
        extra = next((size for size in self.sizes if size >= real), real) - real
        samples, seeds = [*samples, *[samples[-1]] * extra], [*seeds, *[seeds[-1]] * extra]
        observation, model = self.observation(samples), self.policy.model
        shape, count = (self.policy.config.chunk_size, self.policy.config.max_action_dim), self.policy.config.num_steps
        with torch.no_grad():
            if noise_scale:
                path = sample_path(model._rl_velocity_function(observation), shape, count, noise_scale, seeds, self.device).rows(slice(real))
                return path.latents[-1][..., :6].float().cpu().numpy(), path
            noise = torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(int(seed))) for seed in seeds]).to(self.device)
            return model.sample_actions_entity(*observation, noise=noise, return_tracking=False)[0][:real, :, :6].float().cpu().numpy(), None

    def targets(self, chunk, previous_applied, limits):
        """One chunk as joint targets in radians."""
        last = encode_joints(previous_applied, limits).astype(np.float32)
        return decode_joints(decode_actions(chunk[:ROWS], last, self.normalization), limits)


@dataclass
class Episode:
    name: str
    start: str
    seed: int
    keep_motion: bool = False
    decisions: list = field(default_factory=list)  # Each with its time, seed and rows carried out; for learning also sample and latents.
    outcome: dict = None

    @property
    def success(self):
        """None for an error, which says nothing about the policy."""
        return None if self.outcome is None or 'error' in self.outcome else bool(self.outcome['success'])


def command_wobble(episodes, sigma_s=.075):
    """Fast wobble of the commanded arm joints in degrees: RMS difference from a Gaussian smoothing, averaged over the five joints.

    Taken from the target rows that were carried out, 30 a second. Only for the log.
    """
    reach = np.arange(-9, 10)
    weights, square, count = np.exp(-.5 * (reach / 30 / sigma_s) ** 2), np.zeros(5), 0
    for episode in episodes:
        rows = {}
        for decision in episode.decisions:
            if 'targets' in decision:
                first = round(decision['time_s'] * 30)
                rows.update({first + i: row for i, row in enumerate(decision['targets'][:decision['rows'], :5])})  # The next chunk's first row replaces the last one's end.
        frames = sorted(rows)
        if len(frames) < 2 or frames[-1] - frames[0] != len(frames) - 1:
            continue
        path = np.degrees([rows[frame] for frame in frames])
        near = np.arange(len(path))[:, None] + reach
        share = weights * ((near >= 0) & (near < len(path)))
        smooth = (path[near.clip(0, len(path) - 1)] * share[..., None]).sum(1) / share.sum(1, keepdims=True)
        square, count = square + ((path - smooth) ** 2).sum(0), count + len(path)
    return float(np.sqrt(square / count).mean()) if count else None


@dataclass
class Known:
    """What the learner needs to know about a prepared start."""
    folder: object
    limits: np.ndarray


def known_by_now(beliefs, episode, arrays, limits, errors=None):
    """A copy of what the robot of this episode knows after the observations that came with ``arrays``; ``beliefs`` keeps it for the next ones."""
    from copy import copy

    from so101.control_model.seen_command import JAW, Belief, Errors
    from so101.control_model.seen_scene import believe, wrist_rig

    if 'since_joints' not in arrays:
        raise ValueError('this episode server does not send every observation; it is too old for a seen command')
    belief, rig = beliefs.setdefault(episode.name, Belief(float(limits[JAW, 0]), errors or Errors())), wrist_rig()
    jaw, told = arrays['since_joints'][:, JAW], arrays['since_applied'][:, JAW]
    return copy(believe(belief, arrays['since_piece'], arrays['since_arm'][:, rig['link']], rig, jaw, np.where(np.isfinite(told), told, jaw)))


def play(*args, **kwargs):
    """``play_steps`` to its end."""
    steps = play_steps(*args, **kwargs)
    while True:
        try:
            next(steps)
        except StopIteration as end:
            return end.value


def play_steps(episodes, known, clients, policy, renders, noise_scale=0., keep=False, most=32, share=.6, hold=.3, patience=.004, silence=900., more=lambda: True, fits=lambda client, episode: True, most_busy=None, most_withdrawn=None, source=None):
    """Run ``episodes`` on the slots of ``clients``. Fills in each outcome and, with ``keep``, each decision. Returns timings.

    ``fits`` says whether a client's server has the start of an episode; the others wait for a slot of another one.
    A batch waits until ``share`` of the running episodes are ready for it, at most ``hold`` seconds.
    Once ``more()`` is false no further episode begins; the running ones end, the others keep no outcome.
    A decision's noise comes from the episode's seed and the decision's number, so slots and batches do not matter.
    ``most_busy``: once no episode waits for a slot any more, one whose slot has worked longer than this many seconds on it is withdrawn at
    its next decision. That counts as an error, not as a failure: its outcome says so, and the server keeps its states.
    ``most_withdrawn``: at most so many; the others play to their end.
    Yields after every round, whether it decided something, so that a caller can do other work in between.
    ``source()``: the next episode, or None for now, when none of the list is left; so plays can go on without end.
    """
    import torch

    waiting, running, reserved, rendered, beliefs = list(episodes)[::-1], {}, {}, [], {}
    clock = dict(render_wait=0., decide=0., decisions=0, batches=0)
    slots = [(client, slot) for client, info in clients for slot in range(info['slots'])]

    def follower(place):
        """The episode this slot goes on with. It keeps its place until the running one ends."""
        if not more():
            return None
        if source is not None and place not in reserved and not waiting and (fresh := source()) is not None:
            waiting.append(fresh)
        if place not in reserved and (own := next((i for i in range(len(waiting) - 1, -1, -1) if fits(place[0], waiting[i])), None)) is not None:
            reserved[place] = waiting.pop(own)
        episode = reserved.get(place)
        return episode and (episode.name, episode.start, episode.keep_motion)

    for place in slots:
        if (first := follower(place)) is not None:
            running[place] = reserved.pop(place)
            place[0].begin(place[1], *first)
    begun = last = time.perf_counter()
    asked, busy, withdrawn, told = dict.fromkeys(running, begun), {}, 0, 0
    while running:
        for client, _ in clients:
            for slot, info, arrays in client.answers():
                place, last = (client, slot), time.perf_counter()
                episode = running[place]
                busy[episode.name] = busy.get(episode.name, 0.) + last - asked.get(place, last)
                asked[place] = last
                if 'refused' in info:
                    raise RuntimeError(f'{episode.name}, then {reserved.get(place)}: {info["refused"]}')
                if 'ended' in info:
                    episode.outcome = info['ended']
                    if episode.outcome.get('failure') == 'abandoned':
                        episode.outcome['error'] = f'withdrawn after {busy[episode.name]:.0f} s'
                    beliefs.pop(episode.name, None)
                    if episode.decisions and 'final_time_s' in arrays:  # The last chunk may not have run to its end.
                        done = round((float(arrays['final_time_s'][-1]) - episode.decisions[-1]['time_s']) * 30) + 1
                        episode.decisions[-1]['rows'] = int(np.clip(done, 1, ROWS))
                    del running[place]
                    if info.get('episode') is None:
                        if place in reserved and more():  # Promised to this slot, whose process was lost meanwhile. It begins anew.
                            running[place] = reserved.pop(place)
                            client.begin(slot, running[place].name, running[place].start, running[place].keep_motion)
                        continue
                    episode = running[place] = reserved.pop(place)
                elif place in reserved and not waiting and (idle := next((other for other in slots if other not in running and fits(other[0], reserved[place])), None)) is not None:
                    running[idle] = reserved.pop(place)  # Its slot is still busy, another has nothing left to do.
                    asked[idle] = time.perf_counter()  # What the slot did before is none of this try's work.
                    idle[0].begin(idle[1], running[idle].name, running[idle].start, running[idle].keep_motion)
                if info['episode'] != episode.name:
                    raise RuntimeError(f'slot {slot} runs {info["episode"]}, not {episode.name}')
                frame, start = round(float(arrays['time_s'][-1]) * 30), known[episode.start]
                seed = int(np.random.SeedSequence([episode.seed, len(episode.decisions)]).generate_state(1)[0]) & 0x7fffffff
                episode.decisions.append(dict(time_s=float(arrays['time_s'][-1]), rows=ROWS, applied=arrays['previous_applied'][-1], seed=seed))
                look = dict(frame=frame, seed=seed, joints=arrays['joints'], previous_applied=arrays['previous_applied'], arm_poses=arrays['arm_poses'], body_poses=arrays['body_poses'])
                if getattr(renders, 'tells', False):
                    look.update(belief=known_by_now(beliefs, episode, arrays, start.limits, renders.errors), attempt=f'{episode.seed}:{episode.start}')  # Not the name: played again, an episode gets the same errors.
                renders.ask(slots.index(place), start.folder, look)
        decided = False
        began = time.perf_counter()
        fresh = [(slots[number], sample) for number, sample in renders.ready(patience)]  # Workers return copies, so keys are plain numbers.
        if fresh and not rendered:
            oldest = time.perf_counter()
        rendered += fresh
        clock['render_wait'] += time.perf_counter() - began
        # One decision costs the GPU nearly as much as sixteen, so wait for company, but not for a slow slot.
        if rendered and (len(rendered) >= min(most, share * len(running)) or time.perf_counter() - oldest >= hold):
            now, rendered, oldest = rendered[:most], rendered[most:], time.perf_counter()
            began = last = time.perf_counter()
            rows = [running[place].decisions[-1] for place, _ in now]
            chunks, path = policy.decide([sample for _, sample in now], [row['seed'] for row in rows], noise_scale)
            for i, ((place, sample), row) in enumerate(zip(now, rows, strict=True)):
                episode = running[place]
                if keep:
                    row.update(sample=sample, latents=None if path is None else path.latents[:, i].cpu(), **({} if path is None or path.probs is None else dict(probs=path.probs[:, i].cpu())))
                row['targets'] = policy.targets(chunks[i], row['applied'], known[episode.start].limits)
                asked[place] = time.perf_counter()
                if most_busy and not waiting and not reserved and busy.get(episode.name, 0.) > most_busy and (most_withdrawn is None or withdrawn < most_withdrawn):
                    withdrawn += 1
                    place[0].abandon(place[1], episode.name)
                else:
                    place[0].act(place[1], episode.name, row['targets'], follower(place))
            clock['decide'] += time.perf_counter() - began
            clock['decisions'] += len(now)
            clock['batches'] += 1
            decided = True
        quiet = time.perf_counter() - last
        if quiet < STILL_S:
            told = 0
        elif quiet > (told + 1) * STILL_S:
            told = int(quiet / STILL_S)
            owed = {slots.index(place) for place in running} & set(getattr(renders, 'open', {}))
            print(time.strftime('%T'), f'PLAY STANDS STILL for {quiet:.0f} s: {len(running)} tries run, {len(owed)} wait for pictures of workers {renders.owing() if owed else {}},',
                  f'{sum(slot in client.waiting for client, slot in running)} for the play server. {[episode.name for episode in running.values()][:5]}', flush=True)
        if quiet > silence:
            raise TimeoutError(f'no answer for {silence:.0f} s; open: {[episode.name for episode in running.values()][:5]}')
        yield decided
    return dict(clock, wall_s=time.perf_counter() - begun, render_busy=renders.busy)
