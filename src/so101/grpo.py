"""GRPO for the robot model: plays the same start several times with a little noise, and makes the tries that worked likelier than those that failed.

An update: a few starts, each played eight times by the weights as they are now. Within a start that came back mixed success
counts, and among the successes a little less time and smoother moves; where all tries worked only time and smoothness count; a
start that no try solved goes to the planner. Then a few steps on all of them, each decision against the probability it was drawn
with. No lessons. The state is saved after every update, so a run can be stopped and go on at any boundary, also with other
settings. All settings are in one file a run (``Settings``); nothing is read from the environment. At every start the trainer
writes all of them, and which differ from the usual, into the run's folder and its log."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, fields
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import time
import tomllib

import numpy as np

from so101.grpo_direction import looked_at, remember, went
from so101.grpo_starts import StartRule, Starts, group_of
from so101.grpo_tries import SlotClient, for_the_planner, save_try


@dataclass(frozen=True)
class Settings:
    """The usual values are those of grpo-2. Folders and files may begin with ~."""
    # Where
    weights: str  # A checkpoint folder: where a new run begins. One that goes on takes its own state.
    server: str  # The play server's exchange folder.
    server_memory: str  # A folder that everything using this play server shares: the server counts requests, and says hello only once.
    starts_file: str  # Rows of training starts, in the order they are played. It may grow while the run goes on.
    recordings: str  # The data folder the rows' trajectories are in.
    robots: str  # The folder with robot-*.json.
    panel: str  # The folder of the closing panel: rows.pkl and images.npy.
    barred_piles: str  # JSON with ``barred``: never played.
    planner_plays: str = ''  # Where starts that no try solved are handed over. Empty: nowhere.
    engine_sha256: str = ''  # Of the play server's engine, for that hand-over.
    give_way_to: str = ''  # A file with ``at`` and ``idle_s`` of someone playing in the simulator: while they do, this waits.
    mix: str = ''  # In words, for the log: what kinds of starts the list holds.
    # An update
    starts: int = 10
    tries: int = 8
    updates_ahead: int = 2  # So many updates' starts are in preparation on the server. A moved starting point reaches the plays that much later.
    start_rule: StartRule = field(default_factory=StartRule)
    noise: float = .3  # Added at every denoising step while playing; only differences through it can be learned.
    open_table: bool = True  # No walls around the table in the pictures, as on the simulator's page.
    efficiency: float = .5  # Of time and smoothness, where all tries worked.
    efficiency_if_mixed: float = .1  # The same among the successes of a mixed start, where success itself counts 1.
    # Learning
    image_layers: int = 12  # So many last layers of the image encoder learn too.
    decisions_a_try: int = 10  # So many by lot; 0: all. The outcome hangs on all of them, and the noise of those left out counts as chance. About .24 s of learning each.
    passes: int = 2  # Over one update's tries at most; a further one only while the change is below ``least_change``.
    least_change: float = .03
    steps_a_pass: int = 4
    rate: float = 1.25e-7  # At the beginning of a new run; then it follows the next three.
    double_rate_under: float = .03  # Share of probabilities outside the clip after an update.
    no_more_passes_over: float = .15
    take_back_over: float = .2
    highest_rate: float = 4e-6
    most_apart: float = .05  # A decision whose stored probability is further than this from what the weights that played give it is left out.
    micro_batch: int = 8
    # Watching and keeping
    panel_every: int = 10
    keep_every: int = 10  # Weights, and their running mean.
    mean_over: float = 10.  # Updates.
    least_closing: float = .77  # The panel's closes_on_time and turn_share; below either, in the weights or their mean, the run ends.
    least_turn: float = .35
    keep_recordings_of: int = 2  # Of so many starts one try each; the others' files go after the update. Their lines stay.
    # The machine
    seed: int = 11
    slots: int = 32
    render_workers: int = 4
    graphics_gb: float = 34.
    most_busy_s: float = 300.  # A try whose slot has worked this long is withdrawn, at most 3% of them.

    def __post_init__(self):
        for name in ('starts', 'tries', 'updates_ahead', 'passes', 'steps_a_pass', 'micro_batch', 'panel_every', 'keep_every', 'slots', 'render_workers'):
            if getattr(self, name) < 1:
                raise ValueError(f'{name} must be at least 1')
        if self.decisions_a_try < 0:
            raise ValueError('decisions_a_try: so many, or 0 for all')
        if not self.noise > 0 or self.tries < 2:
            raise ValueError('nothing to learn without noise or from a single try')
        if self.planner_plays and not self.engine_sha256:
            raise ValueError('the planner must know which engine played')


def read_settings(file):
    """From a TOML file. A name that is none of the settings is an error, so that nothing is switched by a slip."""
    given = tomllib.loads(Path(file).read_text())
    rule = given.pop('start_rule', {})
    for known, names in ((StartRule, rule), (Settings, given)):
        if unknown := set(names) - {f.name for f in fields(known)}:
            raise ValueError(f'{file}: no such settings: {sorted(unknown)}')
    rule = {name: tuple(value) if isinstance(value, list) else value for name, value in rule.items()}
    return Settings(**{name: os.path.expanduser(value) if isinstance(value, str) else value for name, value in given.items()}, start_rule=StartRule(**rule))


def unusual(settings):
    """``{name: [value, usual value]}`` of what has a usual value and differs from it."""
    found = {}
    for part, usual, prefix in ((settings, {f.name: f.default for f in fields(Settings)}, ''), (settings.start_rule, {f.name: f.default for f in fields(StartRule)}, 'start_rule.')):
        for name, value in usual.items():
            if name != 'start_rule' and isinstance(value, (bool, int, float, str, tuple)) and getattr(part, name) != value and name not in ('planner_plays', 'engine_sha256', 'give_way_to', 'mix'):
                found[prefix + name] = [getattr(part, name), value]
    return found


def say(*words):
    print(time.strftime('%T'), *words, flush=True)


def worth(groups, efficiency, if_mixed):
    """Per try what it teaches, and per start ``mixed``, ``all succeeded``, ``all failed`` or ``error``.

    In a mixed start success against the start's share, in units of its spread. Among the successes of a start less time and smoother moves, each against their mean."""
    from so101.rollout_policy import command_wobble

    values, kinds = [], []
    for group in groups:
        success, known = np.array([bool(e.success) for e in group], float), np.array([e.success is not None for e in group])
        value, won = np.zeros(len(group)), known & (success > 0)
        share = success[known].mean() if known.any() else 0.
        kinds.append('error' if not known.any() else 'mixed' if 0 < share < 1 else 'all succeeded' if share else 'all failed')
        if kinds[-1] == 'mixed':
            value[known] = (success[known] - share) / success[known].std()
        weight = if_mixed if kinds[-1] == 'mixed' else efficiency
        if won.sum() > 1 and weight:
            took = np.array([e.outcome['episode_s'] if w else np.nan for e, w in zip(group, won)])
            rough = np.array([command_wobble([e]) or np.nan if w else np.nan for e, w in zip(group, won)], float)
            for part, own in ((.7, took), (.3, rough)):
                if np.isfinite(own[won]).all() and own[won].mean() > 0:
                    gain = np.clip((own[won].mean() - own[won]) / own[won].mean(), -1, 1)
                    value[won] += weight * part * (gain - gain.mean())
        values.append(value)
    return values, kinds


def gpu_seconds():
    """``{pid: seconds of GPU time so far}`` of every program, as the Mac's graphics driver counts them."""
    try:
        text = subprocess.run(['ioreg', '-r', '-c', 'AGXDeviceUserClient', '-l', '-w0'], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    found, spent = defaultdict(float), 0.
    for line in text.splitlines():
        if '"AppUsage"' in line:
            spent = sum(int(value) for value in re.findall(r'"accumulatedGPUTime"=(\d+)', line)) / 1e9
        elif '"IOUserClientCreator"' in line and (pid := re.search(r'pid (\d+)', line)):
            found[int(pid[1])] += spent
            spent = 0.
    return dict(found)


class Trainer:
    settle_s = 5.

    def __init__(self, settings, out, stop=()):
        """``stop``: files whose presence ends the run after the update, besides OUT/STOP."""
        import torch

        from so101.control_model import rl_update
        from so101.control_model.image_parts import image_parts
        from so101.control_model.mask_head import attach_mask_head
        from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
        from so101.rollout_policy import ROWS, BatchPolicy
        from so101.trajectory_data import decode_actions, decode_joints, encode_joints

        self.torch, self.rl_update, self.s, self.out = torch, rl_update, settings, Path(out)
        self.stops = [self.out / 'STOP', *map(Path, stop)]
        (self.out / 'attempts').mkdir(parents=True, exist_ok=True)
        self.log, self.state_file, self.played_file = self.out / 'log.jsonl', self.out / 'state.pt', self.out / 'played.pt'
        state = torch.load(self.state_file, map_location='cpu', weights_only=False) if self.state_file.exists() else None
        self._write_settings(state['update'] if state else 0)
        torch.mps.set_per_process_memory_fraction(settings.graphics_gb * 1e9 / torch.mps.recommended_max_memory())
        loaded = load_entity_checkpoint(Path(settings.weights), 'mps')
        self.policy, self.config, self.normalization = loaded
        model = self.policy.model
        self.policy.float().eval()
        model.box_to_base = .78
        for p in model.vlm_with_expert.get_vlm_model().parameters():
            p.requires_grad_(False)
        self.learns = {key: p for key, p in self.policy.named_parameters() if p.requires_grad}
        if settings.image_layers:
            if model.open_image_layers != settings.image_layers:
                raise ValueError(f'the checkpoint holds {model.open_image_layers} layers of the image encoder open, not {settings.image_layers}')
            for key, p in image_parts(model, settings.image_layers).items():
                p.requires_grad_(True)
                self.learns[key] = p
        model.rl_train_full_model = True
        self.mask_head = state['masks']['model'] if state else torch.load(Path(settings.weights) / 'mask_head.pt', map_location='cpu', weights_only=True)
        attach_mask_head(self.policy, self.mask_head)  # It is not trained here, only kept beside the weights.
        say(len(self.learns), 'tensors learn,', sum(p.numel() for p in self.learns.values()), 'numbers')
        if state:
            with torch.no_grad():
                for key, value in state['learned'].items():
                    self.learns[key].copy_(value.to(self.learns[key]))

        class Policy(BatchPolicy):
            def targets(self, chunk, previous_applied, limits):
                """What is sent, as a view of the whole plan, which is saved with the try."""
                return decode_joints(decode_actions(chunk, encode_joints(previous_applied, limits).astype(np.float32), self.normalization), limits)[:ROWS]
        self.acting = Policy(loaded, sizes=(8, 12, 16, 24, 32))
        self.learner = rl_update.Learner(self.learns.values(), lambda samples: model._rl_velocity_function(self.acting.observation(samples)), lambda: torch.zeros(()), settings.rate, batch=settings.micro_batch, device='mps',
                                         sft_share=0., most_decisions=settings.decisions_a_try or None, seed=settings.seed)
        if state:
            self.learner.restore(state['learner'])
            for group in self.learner.optimizer.param_groups:  # The limit may have been lowered since.
                group['lr'] = min(group['lr'], settings.highest_rate)
        self.learner.between = self._between
        self.mean = {key: state['mean'][key].to(p) if state else p.detach().clone() for key, p in self.learns.items()}
        self.update, self.waited = state['update'] if state else 0, 0.
        self.saved_tasks = state and state['tasks']  # The play server is reached only in ``run``: that empties its slots.
        self.goes_back_to = state and state.get('goes_back_to')  # Set by hand where a run went on from earlier weights; every line of the log says it from then on.
        self.ask_panel = None

    def _write_settings(self, update):
        every, differs = asdict(self.s), unusual(self.s)
        code = subprocess.run(['git', '-C', str(Path(__file__).parent), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        row = dict(after_update=update, at=time.strftime('%FT%TZ', time.gmtime()), checkout=code, differs_from_the_usual=differs, settings=every)
        with (self.out / 'settings.jsonl').open('a') as file:
            file.write(json.dumps(row) + '\n')
        say('SETTINGS', json.dumps(every))
        say('DIFFERENT FROM THE USUAL [now, usual]:', json.dumps(differs) if differs else 'nothing')

    def _reach_the_server(self):
        from so101.trajectory_data import load_trajectory

        s, self.server = self.s, Path(self.s.server)
        place = Path(s.server_memory) / self.server.name
        place.mkdir(parents=True, exist_ok=True)
        self.client, hello = SlotClient(self.server, place / 'client.json'), place / 'server.json'
        known = json.loads(hello.read_text()) if hello.exists() else {}
        self.info = known['info'] if known.get('server') == str(self.server) else self.client.hello()
        hello.write_text(json.dumps(dict(server=str(self.server), info=self.info)))
        if self.info['mode'] != 'training':
            raise ValueError('never learn from tries of an evaluation server')
        self.client.empty()
        self.asked_file, self.known = place / 'starts.json', {}
        # Of this run's own list only refusals are believed from an earlier process; the rest is prepared anew, which takes seconds. Else one start that was never answered holds up all behind it,
        # and one that was dropped here while its "ready" was under way counts as ready later although the server has it no more (that ended update 31 of grpo-2). The server refuses to prepare a start twice, so it forgets it first.
        before = json.loads(self.asked_file.read_text()) if self.asked_file.exists() else {}
        own = {row['name'] for row in json.loads(Path(s.starts_file).read_text())}
        again = {name for name, said in before.items() if said == 'asked' or 'FileExistsError' in said or said == 'ready' and re.sub(r'_[\d-]+s$', '', name) in own}
        self.asked = {name: said for name, said in before.items() if name not in again}
        for name in again:
            self.client.drop(name)
        if again:
            time.sleep(self.settle_s)  # Until the server has forgotten them.
        self.client.prepared()  # Answers about what is forgotten now. A refusal among them would only be repeated.
        self.barred = set(json.loads(Path(s.barred_piles).read_text())['barred'])
        self.load = lambda row: load_trajectory(Path(s.recordings) / 'trajectories' / row['trajectory'])

        def ask(row):
            if row['name'] not in self.asked:
                self.client.add(row['name'], row['trajectory'], row['late'], row.get('limit_s'))
                self.asked[row['name']] = 'asked'
        self.starts = Starts(self.load, ask, s.start_rule, self.saved_tasks, ahead=s.updates_ahead * s.starts)

    def make_way(self, most):
        """While someone plays in the simulator this waits, at most ``most`` seconds at a time."""
        began = time.time()
        while self.s.give_way_to and time.time() - began < most:
            try:
                wanted = json.loads(Path(self.s.give_way_to).read_text())
                if time.time() - wanted['at'] > 15 or wanted['idle_s'] > 30:
                    break
            except (OSError, ValueError, KeyError):
                break
            time.sleep(.5)
        self.waited += time.time() - began

    def _gpu_share(self, began, before):
        """How much of the time since ``began`` the GPU worked for this machine's programs together."""
        now = gpu_seconds()
        return round(sum(value - before[pid] for pid, value in now.items() if pid in before and value >= before[pid]) / max(1e-9, time.time() - began), 2)

    def _free(self):
        held = round(self.torch.mps.driver_allocated_memory() / 1e9, 1)
        gc.collect()
        self.torch.mps.empty_cache()
        return held

    def _between(self):
        """Between two batches of learning."""
        self.make_way(600)
        self._footprint()

    def _footprint(self, every=5.):
        """Keeps the most memory this and its render workers held together, looked at every few seconds of play and learning."""
        import psutil

        from so101.control_model.dense_render_memory import footprint
        if time.time() - getattr(self, 'measured', 0) < every:
            return
        self.measured, total = time.time(), 0
        for process in [psutil.Process(), *psutil.Process().children(recursive=True)]:
            try:
                total += footprint(process.pid)
            except (RuntimeError, psutil.Error):
                pass
        self.most_memory = max(getattr(self, 'most_memory', 0), total)

    def _ready(self):
        """New rows of the list, answers of the server, and what is to be prepared next."""
        from so101.rollout_policy import Known

        for row in json.loads(Path(self.s.starts_file).read_text()):
            if row['name'] not in self.starts.base:
                pile = row['trajectory'].split('/')[0]
                if row.get('use') != 'training' or pile in self.barred or int(sha256(pile.encode()).hexdigest(), 16) % 5 == 0:
                    raise ValueError(f"{row['name']} is not for training")
                self.starts.add(row)
        for answer in self.client.prepared():
            if answer['start'] in self.asked:  # Not what was dropped meanwhile.
                self.asked[answer['start']] = 'ready' if answer.get('ready') else 'refused: ' + answer['refused']
        self.asked_file.write_text(json.dumps(self.asked))  # At once: an answer can be read only once.
        ready = self.starts.ready(self.asked)
        self.starts.plan(np.random.default_rng([self.s.seed, self.update, len(self.starts.refused), 7]))
        self.asked_file.write_text(json.dumps(self.asked))
        for name in ready:
            if name not in self.known:
                trajectory = self.load(self.starts.rows[name])
                self.known[name] = Known(trajectory.folder, trajectory.joint_limits)
        return ready

    def play(self, patience=1200.):
        """One update's tries. Returns what is learned from, and the log's line so far."""
        from so101.control_model.seen_command import Errors
        from so101.rollout_policy import Episode, Renders, command_wobble, play_steps

        s, began, before = self.s, time.time(), gpu_seconds()
        row = dict(update=self.update, at=time.strftime('%FT%TZ', time.gmtime()), starts=s.starts, tries_a_start=s.tries, mix=s.mix, noise=s.noise)
        renders = Renders(s.render_workers, self.config, self.normalization, kept=6, errors=Errors(), open_table=s.open_table)
        try:
            while len(ready := self._ready()) < s.starts:
                if time.time() - began > patience:
                    raise TimeoutError(f'only {len(ready)} starts are ready')
                time.sleep(2)
            chosen, playing = ready[:s.starts], time.time()
            rows, new = {name: self.starts.rows[name] for name in chosen}, self.starts.take(chosen)
            self._tell_what_is_played(chosen, rows)
            groups = [[Episode(f'u{self.update}-{g}-{e}-{int(began)}', name, seed=int(np.random.SeedSequence([s.seed, self.update, g, e]).generate_state(1)[0]), keep_motion=True) for e in range(s.tries)] for g, name in enumerate(chosen)]
            slow_first = sorted(range(len(chosen)), key=lambda g: (-min(rows[chosen[g]]['pieces'] // 40, 2), -rows[chosen[g]]['before_s']))  # Begun last, tries in large piles would leave the other slots empty at the end.
            steps = play_steps([e for g in slow_first for e in groups[g]], self.known, [(self.client, dict(self.info, slots=min(self.info['slots'], s.slots)))], self.acting, renders, s.noise, keep=True, most=32, hold=.8,
                               most_busy=s.most_busy_s, most_withdrawn=int(.03 * s.starts * s.tries))
            while True:
                self.policy.model.picture_features = None  # The mask head would read them; nobody asks it here.
                try:
                    next(steps)
                except StopIteration as end:
                    clock = end.value
                    break
                self.make_way(1.)  # No longer: the server and the tries' own clocks go on.
                self._footprint()
            row.update(waited_for_starts_s=round(playing - began, 1), collect_s=round(time.time() - began, 1), attempts_an_hour=round(3600 * s.starts * s.tries / clock['wall_s']), decisions_made=clock['decisions'],
                       play_s=dict(all=round(clock['wall_s'], 1), deciding=round(clock['decide'], 1), waiting_for_pictures_or_physics=round(clock['render_wait'], 1)),
                       mean_batch=round(clock['decisions'] / max(1, clock['batches']), 1), gpu_busy_in_play=self._gpu_share(began, before), wobble_deg=command_wobble(e for group in groups for e in group))
        finally:
            renders.close()
        values, kinds = worth(groups, s.efficiency, s.efficiency_if_mixed)
        self._keep_tries(chosen, rows, groups, kinds, row)
        hits = [(sum(bool(e.success) for e in group), sum(e.success is not None for e in group)) for group in groups]
        begins = ['rest' if self.starts.from_rest(name) else round(rows[name]['before_s'], 2) for name in chosen]
        by = {which: [hit for name, hit in zip(chosen, hits) if which in ('all', rows[name]['command'])] for which in (*sorted({rows[name]['command'] for name in chosen}), 'all')}
        # The names in the log are those the dashboard reads.
        row.update(start_s=dict(from_rest=begins.count('rest') / len(begins), each=[[name, begin, *hit] for name, begin, hit in zip(chosen, begins, hits)]), tasks=dict(new=new, seen_before=len(chosen) - new, moved=self.starts.record(chosen, hits), level=self.starts.words()),
                   kinds=dict(Counter(kinds)), success={which: f'{sum(won for won, _ in own)} of {sum(of for _, of in own)}' for which, own in by.items()}, seconds_of_successes=round(float(np.mean([e.outcome['episode_s'] for group in groups for e in group if e.success] or [0])), 2),
                   lost=dict(Counter((e.outcome or {}).get('error', 'no outcome')[:80] for group in groups for e in group if e.success is None)))
        if row['tasks']['moved']:
            say('STARTING POINT MOVED, update', self.update, row['tasks']['moved'])
        return dict(update=self.update, chosen=chosen, rows=rows, groups=groups, kinds=kinds, values=values, row=row, tasks=self.starts.state(), began=began)

    def _tell_what_is_played(self, chosen, rows):
        """now.json, for the dashboard: the starts of the update that is being played, by the number in their tries' names. The log has them only once it is over."""
        part = self.out / 'now.part'
        part.write_text(json.dumps(dict(update=self.update, at=time.strftime('%FT%TZ', time.gmtime()), starts={
            number: dict(name=name, kind=group_of(rows[name]), command=rows[name]['command'], pieces=rows[name]['pieces'], level='rest' if self.starts.from_rest(name) else rows[name]['before_s']) for number, name in enumerate(chosen)})))
        part.replace(self.out / 'now.json')

    def _keep_tries(self, chosen, rows, groups, kinds, row):
        s, folder = self.s, self.out / 'attempts'
        for name, group, kind in zip(chosen, groups, kinds):
            start, kept = rows[name], 0
            about = {k: v for k, v in start.items() if k not in ('name', 'number', 'seed', 'late', 'trajectory', 'kind')}
            states_wanted = 2 if sum(bool(e.success) for e in group) <= 3 else 1  # Of failed tries, for the planner: from another engine build it can't repeat a try, only go on from its states.
            for number, e in enumerate(group):
                states = self.server / 'states' / f'{e.name}.states'
                if states.exists():
                    if e.success is False and kept < states_wanted:
                        kept += 1
                    else:
                        states.unlink()
                if e.success is not None:
                    save_try(folder, e, dict(about, start=name, number=number, repeat=self.update, kind=start['kind'], pile=start['trajectory'].split('/')[0], trajectory=start['trajectory'], late=start['late'], group=kind, for_score=False),
                             self.server, dict(name=f'{self.out.name} update {self.update - 1} from {Path(s.weights).name}', told={}, noise=s.noise), s.noise)
            if kind == 'all failed':
                with (self.out / 'all-failed.jsonl').open('a') as file:
                    file.write(json.dumps(dict(start, update=self.update, attempts=[e.name for e in group])) + '\n')
                if s.planner_plays and start['command'] != 'view':  # The planner's corrections know no views.
                    row.setdefault('to_the_planners', []).append([name, for_the_planner(folder, [e.name for e in group], s.engine_sha256, self.update, s.planner_plays)])

    def learn(self, played):
        """The steps on one update's tries. Changes the weights; returns what the log says about it."""
        s, torch, began, before = self.s, self.torch, time.time(), gpu_seconds()
        groups, values, kinds = played['groups'], played['values'], played['kinds']
        self.rl_update.advantages = lambda _: (values, kinds.count('mixed'))  # The learner asks this one place what each try is worth.
        looked = looked_at(self.learner.parameters, self.learner.optimizer.state_dict())
        halves = np.random.default_rng([s.seed, self.update, 2]).permutation(len(groups)) % 2  # By lot, only to measure how much two halves of the starts agree.
        found = self.learner.several(groups, s.noise, passes=s.passes, parts=s.steps_a_pass, enough=s.no_more_passes_over, too_far=s.take_back_over, least=s.least_change, most_apart=s.most_apart, halves=halves)
        if way := went(looked, looked_at(self.learner.parameters, self.learner.optimizer.state_dict())):
            found['direction'] = remember(self.out / 'directions', self.update, way, starts=len(groups), tries=found['tries'])
        if self.learner.left_out:  # Whole, to find out what was wrong with them.
            torch.save(self.learner.left_out, self.out / f'left-out-{self.update}.pt')
            self.learner.left_out = []
        group = self.learner.optimizer.param_groups[0]
        if found['applied'] and found['ratio_outside_clip'] < s.double_rate_under:
            found['rule_would_double_the_rate'] = group['lr'] < Settings.highest_rate  # Said also where a lower limit holds it.
            if group['lr'] < s.highest_rate:
                group['lr'] = min(2 * group['lr'], s.highest_rate)
        else:
            found['rule_would_double_the_rate'] = False
        found['next_learning_rate'] = group['lr']
        if not found['applied']:
            say('WARNING, update', self.update, 'NOT APPLIED:', found.get('why') or 'taken back')
        with torch.no_grad():
            for key, p in self.learns.items():
                self.mean[key].lerp_(p.detach(), 1 / s.mean_over)
        self.learner.last_rows = []
        for e in (e for group in groups for e in group):
            for d in e.decisions:
                d.pop('sample', None)
                d.pop('latents', None)
        self._footprint()
        found.pop('sft_weight', None)
        found['decisions_a_try'] = s.decisions_a_try or 'all'  # Here, not in ``play``: the tries may have been played under other settings.
        return dict({k: round(v, 9 if 'rate' in k else 6) if isinstance(v, float) else v for k, v in found.items()}, learn_s=round(time.time() - began, 1), gpu_busy_in_learning=self._gpu_share(began, before), graphics_held_gb=self._free())

    def look(self):
        """The closing panel of the weights and of their running mean. False in ``fine`` ends the run."""
        from so101.closing_panel import ClosingPanel
        from so101.off_path import robot_geometry

        self.ask_panel = self.ask_panel or ClosingPanel(self.s.panel, robot_geometry(str(sorted(Path(self.s.robots).glob('robot-*.json'))[0])), self.normalization)
        with self.torch.no_grad():
            found = dict(panel=self.ask_panel(self.acting.decide))
            with self._mean_in_place():
                found['panel_mean'] = self.ask_panel(self.acting.decide)
        return found, all(panel['closes_on_time'] >= self.s.least_closing and panel['turn_share'] >= self.s.least_turn for panel in found.values())

    def _mean_in_place(self):
        from contextlib import contextmanager

        @contextmanager
        def swapped():
            own = {key: p.detach().clone() for key, p in self.learns.items()}
            try:
                with self.torch.no_grad():
                    for key, p in self.learns.items():
                        p.copy_(self.mean[key])
                yield
            finally:
                with self.torch.no_grad():
                    for key, p in self.learns.items():
                        p.copy_(own[key])
        return swapped()

    def save(self, weights):
        from so101.control_model.modeling_entity_smolvla import save_entity_checkpoint

        part, torch = self.out / 'state.part', self.torch
        torch.save(dict(update=self.update, learned={key: p.detach().cpu().clone() for key, p in self.learns.items()}, mean={key: value.cpu() for key, value in self.mean.items()}, learner=self.learner.state(), masks=dict(model=self.mask_head),
                        tasks=self.starts.state(), start=self.s.weights, goes_back_to=self.goes_back_to), part)
        if self.state_file.exists():  # The one before stays, in case the newest can't be read.
            (self.out / 'state-previous.pt').unlink(missing_ok=True)
            os.link(self.state_file, self.out / 'state-previous.pt')
        part.replace(self.state_file)
        if weights:
            source = json.loads((Path(self.s.weights) / 'metadata.json').read_text())['source_checkpoint']
            save_entity_checkpoint(self.out / f'weights-{self.update}', self.policy, self.config, source, self.normalization, exist_ok=True)
            with self._mean_in_place():
                save_entity_checkpoint(self.out / f'weights-{self.update}-mean', self.policy, self.config, source, self.normalization, exist_ok=True)

    def identity(self):
        """Of the weights that play: a few of their numbers."""
        return [round(float(p.detach().float().sum()), 4) for _, p in sorted(self.learns.items())[::40]]

    def _tidy(self, played):
        keep = {group[0].name for group in played['groups'][:self.s.keep_recordings_of]} | {name for _, handed in played['row'].get('to_the_planners', []) for name in handed or []}
        for part in ('motion', 'decisions', 'states'):
            for file in (self.out / 'attempts' / part).glob(f'u{self.update}-*'):
                if file.name.split('.')[0] not in keep:
                    file.unlink()

    def _played_already(self):
        """The tries of this update, if they were played with these very weights and the learning after them broke off."""
        found = self.torch.load(self.played_file, map_location='cpu', weights_only=False) if self.played_file.exists() else None
        if not found or found['update'] != self.update or found['after'] != self.identity():
            return None
        say('learns from the saved tries of update', self.update)
        tasks = found['tasks']
        self.starts.used, self.starts.level, self.starts.tries = Counter(tasks['used']), dict(tasks['level']), {k: [list(t) for t in v] for k, v in tasks['tries'].items()}
        return found

    def run(self, until):
        """Plays and learns up to update ``until``, or until a STOP file, or a panel below its limits. Returns the last update."""
        torch = self.torch
        self._reach_the_server()
        try:
            while self.update < until and not any(stop.exists() for stop in self.stops):
                self.update, began, self.waited, self.most_memory = self.update + 1, time.time(), 0., 0
                played = self._played_already()
                if played is None:
                    played = self.play()
                    part = self.out / 'played.part'
                    torch.save(dict(played, after=self.identity()), part)
                    part.replace(self.played_file)
                row = played['row']
                row.update(self.learn(played))
                if self.goes_back_to:
                    row['goes_back_to'] = self.goes_back_to
                if self.update % self.s.panel_every == 0:
                    found, fine = self.look()
                    row.update(found)
                    if not fine:
                        say('THE RUN ENDS: the closing panel is below its limits', json.dumps(found))
                        (self.out / 'STOP').write_text('the closing panel is below its limits\n')
                saving = time.time()
                self.save(self.update % self.s.keep_every == 0 or self.update == until)
                self.played_file.unlink(missing_ok=True)
                row.update(saving_s=round(time.time() - saving, 1), gave_way_s=round(self.waited, 1), footprint_gb=round(self.most_memory / 1e9, 1), update_s=round(time.time() - began, 1))
                with self.log.open('a') as file:
                    file.write(json.dumps(row) + '\n')
                self._tidy(played)
                say(json.dumps(row))
        finally:
            self.client.empty()
        say('ENDED after update', self.update)
        return self.update
