"""RL on the model's own attempts together with the planner's answers, in one update (Matt, Dec 29 15:23Z). Version 1.

An update: STARTS starts (16) x EACH tries (8) from the list, played by the learner's own weights with a little noise.
  mixed groups: success, and among the successes less time and smoother;  all succeeded: time and smoothness only;  all failed: a line in all-failed.jsonl, for the planner to correct.
  In the same step the SFT loss (plan, box, depth, mask), pictures rendered live: ordinary recordings and corrections, half of those from the newest attempts.
The encoder stands still, as in turn-mix; the parts turn-mix taught learn. The mask head has its own optimizer. Every attempt is saved like those of a dagger round, so it can be corrected.

usage: rl_sft.py OUT SERVER STARTS.json     continues from OUT/state.pt; OUT/STOP ends it after the update.
Environment: WEIGHTS (below outputs), HEAD (mask_head.pt), RECORDINGS (data folder of the starts), CORRECTIONS (set), UPDATES, STARTS_EACH=16, EACH=8, RATES, SFT_SHARE, EFFICIENCY, SFT_BATCHES."""
from collections import Counter, defaultdict
import gc
import json
import os
import subprocess
from hashlib import sha256
from pathlib import Path
import queue
import sys
import threading
import time

W = Path(__file__).parent
os.environ.setdefault('WORKERS', '3')
os.environ.setdefault('CODE', os.environ['CODES'] + '/code-closing')
import numpy as np
import torch

import rollouts as r
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
import so101.train_entity_sim as trainer
from so101.control_model import rl_update
from so101.control_model.mask_head import MaskTraining, attach_mask_head
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint, save_entity_checkpoint
from so101.control_model.seen_command import Errors
from so101.rollout_policy import ROWS, BatchPolicy, Episode, Known, Renders, command_wobble, play_steps
from so101.trajectory_data import decode_actions, decode_joints, encode_joints, load_trajectory

import draws
from rl_mix import WEIGHTS, Mix, part_of
from rl_tasks import LADDER, Tasks

ROOT, number, say = Path(os.environ['LEGO_ROOT']), lambda name, usual: type(usual)(os.environ.get(name, usual)), r.say
DATA, NOISE = ROOT / 'data', number('NOISE', .1)
RENDERER = {'samples': 256}


class Timed(BatchPolicy):
    """Where the time of a decision goes: preparing the inputs (collating, words, copying to the GPU), the pictures and the prefix together with the ten denoising steps."""
    parts = Counter()

    def targets(self, chunk, previous_applied, limits):
        """What is sent, as a view of the whole plan, which is saved with the play (21f1f7ff, Jan 1: without it plan_rad was None in the files of RL tries). The learner reads the drawn path, not this."""
        last = encode_joints(previous_applied, limits).astype(np.float32)
        return decode_joints(decode_actions(chunk, last, self.normalization), limits)[:ROWS]

    def observation(self, samples):
        began = time.perf_counter()
        found = super().observation(samples)
        torch.mps.synchronize()
        if not torch.is_grad_enabled() or self.deciding:
            self.parts['inputs_s'] += time.perf_counter() - began
        return found
    deciding = False

    def _decide(self, samples, seeds, noise_scale):
        began, self.deciding = time.perf_counter(), True
        try:
            return super()._decide(samples, seeds, noise_scale)
        finally:
            self.deciding = False
            self.parts['whole_s'] += time.perf_counter() - began
            self.parts['batches'] += 1
            self.parts[f'batches of {next((size for size in self.sizes if size >= len(samples)), len(samples))}'] += 1
            self.parts[f's in batches of {next((size for size in self.sizes if size >= len(samples)), len(samples))}'] += time.perf_counter() - began


class Sft:
    """Live batches: ordinary windows and corrections, each with the told piece's pixels. ``loss()`` adds their gradient and steps the mask head."""

    def __init__(self, policy, config, normalization, masks, ordinary, corrections, seed):
        from so101.control_model.blind_grasps import first_good_frames
        from so101.control_model.dense_wrist_provider import DenseProvider
        from so101.control_model.rolling_native_loader import NativeRolling
        from so101.control_model.rolling_resident import Snapshot
        from so101.control_model.simulation_dataset import EntityTrajectoryDataset
        from so101.corrections import CorrectionBatches

        self.policy, self.config, self.masks, self.count, self.sizes = policy, config, masks, number('SFT_BATCHES', 1), (32, number('CORRECTED', 32))  # The ordinary stream gives 32 at a time.
        provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer=RENDERER)
        provider.seen = Errors()
        blind = first_good_frames([W / f'blind-{corrections}/{part}.json' for part in ('corrections', 'ordinary')])
        if number('NO_EARLY_ROLL', 0):
            import no_early_roll
            no_early_roll.add(blind, corrections)
        snapshot = Snapshot(ordinary)
        untaught = {}  # {pile/trajectory: [(first second, last second)]}: only these moments of a recording are not taught (a push whose hand passes low over the piece). Several files, one passage a line.
        for file in filter(None, os.environ.get('UNTAUGHT', '').split(':')):
            for line in Path(file).read_text().splitlines():
                place, start, end = line.split()
                assert float(start) <= float(end), line
                untaught.setdefault(place, []).append((float(start), float(end)))
        print('moments not taught', sum(map(len, untaught.values())), 'in', len(untaught), 'recordings of the lists', flush=True)

        def make(root, excluded=()):
            found = EntityTrajectoryDataset(root, 50, 4, 4, normalization=normalization, excluded_sources=excluded, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
            found.target_mask, found.blind_grasps, found.untaught_moments = True, blind, untaught
            found.cut_pauses = bool(int(os.environ.get('CUT_PAUSES', 0)))  # The planner's standing still is not taught (Matt's hovering hand, Dec 31).
            if 'corrections' in Path(root).parts and float(os.environ.get('TOLD_PLACES', 0)):  # So many of the grasps among the corrections are told as places, with a free goal, up to the lift (coordinator, Dec 31).
                found.told_places, found.told_place_share = json.loads((W / 'place-goals.json').read_text()), float(os.environ['TOLD_PLACES'])
            found.open_table = float(os.environ.get('OPEN_TABLE', 0))  # Share of the windows drawn without the walls (Matt's page, Dec 31).
            return found
        excluded, self.make = tuple(snapshot.view.split['validation']), make  # make: for sets that join later (loop_fresh.py).
        self.loader = NativeRolling(snapshot, make(snapshot.root, excluded), dict(pile_consumed_cursor=seed * 5000, steps=[]), lambda root: make(root, excluded), workers=number('ORDINARY_WORKERS', 1), ahead=48, renderer=RENDERER, off_path=.5, follow=False, restart_bytes=number('RENDERER_BYTES', 3.8e9))
        self.loader.pool.watch.reserve = 0  # The trainer with its graphics memory counts here too; it ended a run at 56 GB on Dec 29.
        self.corrections = CorrectionBatches(DATA / f'corrections/{corrections}/sft', make, seed=seed, at_decision=.5, groups=2, newest=number('NEWEST', .7), workers=number('CORRECTION_WORKERS', 1), renderer=RENDERER, restart_bytes=number('RENDERER_BYTES', 3.8e9))
        self.barred = set(json.loads((W / 'barred-piles.json').read_text())['barred'])
        self.entries = self.corrections.snapshot.view.report['recordings']
        wrong = {row['trajectory'].split('/')[0] for rid, row in self.entries.items() if self.corrections.snapshot.view.report['corrections'][rid].get('newest') in draws.NEWEST} & self.barred
        added = {line.split('/')[0] for line in (W / 'untaught-test-piles.txt').read_text().splitlines() if line.strip()}  # Test piles named after the set was built: draws.Draw leaves their recordings out.
        assert not wrong - added, ('barred piles among the new corrections', sorted(wrong - added)[:4])
        self.last, self.mix, self.half = {}, Mix(normalization, seed, number('TURNS_LIVE', 2)), None  # What turn-mix-7 was taught beside: turned scenes, closing, going down, pushes with several goals.
        for pool in (self.loader.pool, self.corrections.pool, *((self.mix.live.pool,) if self.mix.live else ())):
            pool.watch.limit, pool.watch.reserve = 64 * 10 ** 9, min(pool.watch.reserve, 4 * 2 ** 30)
        careful = draws.Draw(self.corrections.windows.draw, self.corrections.snapshot, seed, number('UPRIGHT', 1.), self.mix.tally)
        self.drawn_most, self.corrections.windows.draw = careful.most, careful
        # Pictures for the next lessons are made while attempts are played.
        self.ready, self.over = queue.Queue(maxsize=number('LESSONS_AHEAD', 10)), False

        def fill():
            try:
                while not self.over:
                    made = self.corrections.batch(self.sizes[1])
                    while not self.over:
                        try:
                            self.ready.put(made, timeout=1)
                            break
                        except queue.Full:
                            pass
            except Exception as error:
                self.ready.put(error)
        self.filler = threading.Thread(target=fill, daemon=True)
        self.filler.start()

    def corrected(self):
        made = self.ready.get(timeout=600)
        if isinstance(made, Exception):
            raise made
        return made

    between = None

    def loss(self):
        total, parts, began, waited, beside = 0., defaultdict(list), time.time(), 0., 0.
        clock, last_mark = defaultdict(float), began  # Where the seconds of a step go (Dec 31).
        self.masks.zero_grad()
        whole = sum(WEIGHTS.values())
        for k in range(self.count):
            for name, weight in WEIGHTS.items():
                now = time.time()
                if name == 'ordinary':  # The stream gives 32 at a time: half now, half at the next step.
                    fresh = self.half is None
                    batch, self.half = (self.loader.get_batch(self.sizes[0])[0], None) if fresh else (self.half, None)
                    if fresh:
                        self.half, batch = part_of(batch, list(range(16, 32))), part_of(batch, list(range(16)))
                    self.mix.tally['windows, ordinary'] += 16
                else:
                    batch = self.mix.without_waiting(self.corrected()) if name == 'corrections' else None if name == 'turn' else self.mix.pushes()
                self.mix.tally['steps'] += name == 'ordinary'
                waited += time.time() - now
                for part, batch in self.mix.turned() if name == 'turn' else [(1., batch)]:
                    share, masked = part * weight / whole / self.count, 'target_mask' in batch
                    now = time.time()
                    clock['making batches'] += now - last_mark
                    losses = trainer.supervised_batch_losses(self.policy, batch, self.config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=number('LESSON_PIECES', 8), accumulate_gradients=True, loss_scale=share, depth=(.02, .8, 1., 1.) if masked else (.02, .8))[0]
                    total = total + share * losses['loss'].detach()
                    clock['asking for the gradients'] += time.time() - now
                    now = time.time()
                    torch.mps.synchronize()
                    clock['waiting for the gradients'] += time.time() - now
                    if self.between:  # Plays beside the lessons (loop_steady.py): their plans are decided here, between two parts of the step.
                        now = time.time()
                        self.between()
                        beside += time.time() - now
                    for key in ('action_loss', 'mask_loss', 'box_loss', 'depth_loss'):
                        if key in losses and (masked or key == 'action_loss') and not (name == 'turn' and key in ('box_loss', 'depth_loss')):
                            parts[f'{name} {key[:-5]}'].append(float(losses[key]))
                    last_mark = time.time()
                if name == 'ordinary' and fresh:
                    self.loader.committed(self.sizes[0])
        self.masks.step()
        self.last = dict({key: round(float(np.mean(value)), 4) for key, value in parts.items()}, sft_took_s=round(time.time() - began, 1), waited_for_pictures_s=round(waited, 1), **{f'seconds {key}': round(value, 2) for key, value in clock.items()}, **({'plays_took_s': round(beside, 1)} if self.between else {}))
        return total

    def close(self):
        self.over = True
        self.filler.join(60)
        self.loader.close()
        self.corrections.close()
        self.mix.close()


def open_more(policy, count):
    """Earlier layers of the image encoder learn too, from a checkpoint that has fewer open (coordinator, Dec 30 17:45Z). Full precision, and the input of the now first open layer asks for a gradient, as in image_parts.open_image_parts (cb02a07b). The caller saves with image_layers=count, so it is read back in full precision."""
    from so101.control_model.image_parts import image_parts
    own = image_parts(policy.model, count)
    for p in own.values():
        p.data = p.data.float()

    def enter(module, args, kwargs):
        args = tuple(a.float() if isinstance(a, torch.Tensor) and a.is_floating_point() else a for a in args)
        if torch.is_grad_enabled() and args and isinstance(args[0], torch.Tensor) and not args[0].requires_grad:
            args = (args[0].detach().requires_grad_(True), *args[1:])
        return args, kwargs
    policy.model.vlm_with_expert.get_vlm_model().vision_model.encoder.layers[-count].register_forward_pre_hook(enter, with_kwargs=True)
    policy.model.open_image_layers = count


def open_encoder(policy, count):
    """The last ``count`` layers of the image encoder and the connector learn, as in clean-corrections (decided Dec 29 15:35Z). The checkpoint keeps them open: full precision, and the input of the first of them asks for a gradient. 0: the encoder stands still."""
    if not count:
        return {}
    from so101.control_model.image_parts import image_parts
    if policy.model.open_image_layers and policy.model.open_image_layers < count:
        open_more(policy, count)
    assert policy.model.open_image_layers == count, 'the checkpoint holds other layers open'
    own = image_parts(policy.model, count)
    for p in own.values():
        assert p.dtype == torch.float32
        p.requires_grad_(True)
    return own


def values_of(groups, weight, tie=None):
    """Per episode what it teaches. Success against its group in units of the group's spread; among the successes of a group time and smoothness, each against the mean of those, up to ``weight``, in mixed groups up to ``tie`` if given."""
    values, kinds, whole = [], [], weight
    for group in groups:
        success = np.array([bool(e.success) for e in group], float)
        known = np.array([e.success is not None for e in group])
        value, won = np.zeros(len(group)), known & (success > 0)
        share = success[known].mean() if known.any() else 0.
        kinds.append('error' if not known.any() else 'mixed' if 0 < share < 1 else 'all succeeded' if share else 'all failed')
        if kinds[-1] == 'mixed':
            value[known] = (success[known] - share) / success[known].std()
        weight = tie if kinds[-1] == 'mixed' and tie is not None else whole
        if won.sum() > 1 and weight:
            took = np.array([e.outcome['episode_s'] if w else np.nan for e, w in zip(group, won)])
            rough = np.array([command_wobble([e]) or np.nan if w else np.nan for e, w in zip(group, won)], float)
            for part, own in ((.7, took), (.3, rough)):
                if np.isfinite(own[won]).all() and own[won].mean() > 0:
                    gain = np.clip((own[won].mean() - own[won]) / own[won].mean(), -1, 1)
                    value[won] += weight * part * (gain - gain.mean())
        values.append(value)
    return values, kinds


def main(out, server, listed):
    out.mkdir(parents=True, exist_ok=True)
    (out / 'attempts').mkdir(exist_ok=True)
    state_file, weights = out / 'state.pt', os.environ['WEIGHTS']
    state = torch.load(state_file, map_location='cpu', weights_only=False) if state_file.exists() else None
    torch.mps.set_per_process_memory_fraction(number('GB', 36) * 1e9 / torch.mps.recommended_max_memory())
    policy, config, normalization = loaded = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
    policy.float().eval()
    policy.model.box_to_base = .78
    for p in policy.model.vlm_with_expert.get_vlm_model().parameters():
        p.requires_grad_(False)
    learns = {key: p for key, p in policy.named_parameters() if p.requires_grad}
    learns.update(open_encoder(policy, number('IMAGE_LAYERS', 4)))
    say(len(learns), 'tensors learn,', sum(p.numel() for p in learns.values()), 'numbers')
    policy.model.rl_train_full_model = True
    attach_mask_head(policy, torch.load(ROOT / 'outputs' / os.environ['HEAD'], map_location='cpu', weights_only=True) if not state else state['masks']['model'])
    masks = MaskTraining(policy, 2e-4, state and state['masks'])
    policy.model.mask_to_base, policy.model.mask_to_images = number('MASK_TO_BASE', .5), number('MASK_TO_IMAGES', .25)
    if state:
        with torch.no_grad():
            for key, value in state['learned'].items():
                learns[key].copy_(value.to(learns[key]))

    seed = number('SEED', 1)
    sft = Sft(policy, config, normalization, masks, DATA / os.environ.get('ORDINARY_SET', 'sft-audited-20261226'), os.environ['CORRECTIONS'], seed + (state['update'] if state else 0))
    learning = Timed(loaded, sizes=(8, 12, 16, 24, 32))
    learner = rl_update.Learner(learns.values(), lambda samples: policy.model._rl_velocity_function(learning.observation(samples)), sft.loss if number('SFT_SHARE', 1.) else (lambda: torch.zeros(())), 1e-6, most_change=.5, batch=number('BATCH', 8), device='mps',
                                sft_share=number('SFT_SHARE', 1.), most_decisions=number('DECISIONS', 6), seed=seed, tries=4, rates=tuple(map(float, os.environ.get('RATES', '1e-6 3e-6').split())))
    if state:
        learner.restore(state['learner'])
        if 'RL_RATE' in os.environ and not number('SEVERAL', 0):
            for group in learner.optimizer.param_groups:
                group['lr'] = float(os.environ['RL_RATE'])
    renders = None  # The play's renderers live only while tries are played: some 2 GB each.

    # Starts: what the server has ready of the list, each group once, then again in a new order.
    recordings = Path(os.environ.get('RECORDINGS', DATA))
    place = r.H / 'servers' / server.name
    place.mkdir(parents=True, exist_ok=True)
    client, hello = r.client_class()(server, place / 'client.json'), place / 'server.json'
    info = json.loads(hello.read_text())['info'] if hello.exists() and json.loads(hello.read_text())['server'] == str(server) else client.hello()
    hello.write_text(json.dumps(dict(server=str(server), info=info)))
    assert info['mode'] == 'training', 'never learn from attempts of an evaluation server'
    client.empty()
    asked_file, barred = place / 'starts.json', sft.barred
    asked, known = json.loads(asked_file.read_text()) if asked_file.exists() else {}, {}

    def ask(row):
        if row['name'] not in asked:
            client.add(row['name'], row['trajectory'], row['late'], row.get('limit_s'))
            asked[row['name']] = 'asked'
    levels = os.environ.get('LEVELS') == '1'  # The starting point follows success (rl_levels.py).
    if levels:
        from rl_levels import Levels
    tasks = (Levels if levels else Tasks)(lambda row: load_trajectory(recordings / 'trajectories' / row['trajectory']), ask, state and state.get('tasks') or os.environ.get('TASKS_FROM') and torch.load(os.environ['TASKS_FROM'], map_location='cpu', weights_only=False)['tasks'] or dict(used={name: n for name, n in (state or {}).get('used', {}).items()}), ahead=number('AHEAD', 4) * number('STARTS_EACH', 16))

    def take_in():
        """New lines of the list, answers of the server, and what is to be prepared next; so the list may grow while this runs."""
        for row in json.loads(listed.read_text()):
            if row['name'] not in tasks.base:
                assert row.get('use') == 'training' and row['trajectory'].split('/')[0] not in barred and int(sha256(row['trajectory'].split('/')[0].encode()).hexdigest(), 16) % 5, ('not allowed', row['name'])
                tasks.add(row)
        for answer in client.prepared():
            asked[answer['start']] = 'ready' if answer.get('ready') else 'refused: ' + answer['refused']
        ready = tasks.ready(asked)
        tasks.plan(np.random.default_rng([seed, update, len(tasks.refused), 7]))
        asked_file.write_text(json.dumps(asked))
        for name in ready:
            if name not in known:
                trajectory = load_trajectory(recordings / 'trajectories' / tasks.rows[name]['trajectory'])
                known[name] = Known(trajectory.folder, trajectory.joint_limits)
        return ready

    update, began, count, each = state['update'] if state else 0, int(time.time()), number('STARTS_EACH', 16), number('EACH', 8)
    log = out / 'log.jsonl'

    first = {id(p) for key, p in learns.items() if 'vision_model' in key or 'connector' in key}
    lessons = torch.optim.AdamW([dict(params=[p for p in learns.values() if (id(p) in first) == own], lr=rate) for own, rate in ((False, number('SFT_RATE', 1e-5)), (True, number('IMAGE_RATE', 3e-6))) if own is False or first], weight_decay=1e-10)
    begun = state if state and state.get('lessons') else torch.load(ROOT / 'outputs' / os.environ['LESSONS_FROM'], map_location='cpu', weights_only=False) if not state and os.environ.get('LESSONS_FROM') else None
    if begun:  # A fresh optimizer steps by the full rate at first; the one of the lessons run before (its state.pt) goes on calmly.
        lessons.load_state_dict(begun['lessons'])
        for group, rate in zip(lessons.param_groups, (number('SFT_RATE', 1e-5), number('IMAGE_RATE', 3e-6))):  # The saved state would bring the old rates back.
            group['lr'] = rate
    del begun

    # A running mean of what is learned, over about the last five cycles' steps. Only stored and tested, never played with.
    mean = {key: (state['mean'][key].to(p) if state and 'mean' in state else p.detach().clone()) for key, p in learns.items()}

    @torch.no_grad()
    def follow():
        for key, p in learns.items():
            mean[key].lerp_(p.detach(), 1 / number('MEAN_STEPS', 105))

    def burst(steps):
        """The planner's answers alone, a few steps with an optimizer of their own, before the next attempts are played: in the update itself they get one batch and a rate made for RL."""
        began, found = time.time(), []
        for _ in range(steps):
            meanwhile()
            lessons.zero_grad(set_to_none=True)
            sft.loss()
            size = float(torch.nn.utils.clip_grad_norm_(list(learns.values()), 10.))
            if not np.isfinite(size):
                raise FloatingPointError('the gradient of a lesson is not finite')
            lessons.step()
            follow()
            found.append(dict(sft.last, gradient=size))
            if torch.mps.driver_allocated_memory() > number('LESSON_CACHE', 14e9):  # Batches of other sizes leave their buffers behind.
                torch.mps.empty_cache()
        lessons.zero_grad(set_to_none=True)
        return dict(steps=steps, took_s=round(time.time() - began, 1), **{key: round(float(np.mean([row[key] for row in found])), 4) for key in found[0]})

    def share_of_gpu(wall, before={}):
        """Of the time since the last call with None: how much of it the GPU worked for this machine's programs together."""
        spent = r.gpu_seconds()
        if wall is None:
            before.clear()
            before.update(spent)
            return None
        return round(sum(value - before[pid] for pid, value in spent.items() if pid in before and value >= before[pid]) / wall, 2)

    def save(name):
        learned = {key: p.detach().cpu().clone() for key, p in learns.items()}
        torch.save(dict(update=update, learned=learned, mean={key: value.cpu() for key, value in mean.items()}, learner=learner.state(), masks=masks.state(), lessons=lessons.state_dict(), tasks=tasks.state(), start=weights), out / 'state.part')
        if state_file.exists():  # The one before stays, in case the newest can't be read.
            (out / 'state-previous.pt').unlink(missing_ok=True)
            os.link(state_file, out / 'state-previous.pt')
        (out / 'state.part').replace(state_file)
        if name:
            source = json.loads((ROOT / 'outputs' / weights / 'metadata.json').read_text())['source_checkpoint']
            save_entity_checkpoint(out / name, policy, config, source, normalization, exist_ok=True)
            with torch.no_grad():
                for key, p in learns.items():
                    p.copy_(mean[key])
                try:
                    save_entity_checkpoint(out / f'{name}-mean', policy, config, source, normalization, exist_ok=True)
                finally:
                    for key, p in learns.items():
                        p.copy_(learned[key].to(p))

    def identity():
        """Of the weights that play: a few of their numbers."""
        return [round(float(p.detach().float().sum()), 4) for _, p in sorted(learns.items())[::40]]

    def swapped():
        """What the whole machine has read from and written to swap since it started. psutil gives file reads here instead."""
        rows = dict(line.split(':') for line in subprocess.run(['vm_stat'], capture_output=True, text=True).stdout.splitlines()[1:] if ':' in line)
        return dict(swapped_in_gb=int(rows['Swapins'].strip(' .')) * 16384, swapped_out_gb=int(rows['Swapouts'].strip(' .')) * 16384)

    def graphics():
        """Graphics memory held, then what is only kept for reuse goes back, so that the parts of a cycle don't pile up."""
        held = round(torch.mps.driver_allocated_memory() / 1e9, 1)
        torch.mps.empty_cache()
        return held

    def begin(update):
        nonlocal renders
        now = time.time()
        renders = renders or Renders(r.WORKERS, config, normalization, kept=6, errors=Errors())
        while len(ready := take_in()) < count:
            assert time.time() - now < 1200, f'only {len(ready)} starts are ready'
            time.sleep(2)
        chosen = ready[:count]
        rows, fresh = {name: tasks.rows[name] for name in chosen}, tasks.take(chosen)
        groups = [[Episode(f'u{update}-{g}-{e}-{began}', name, seed=int(np.random.SeedSequence([seed, update, g, e]).generate_state(1)[0]), keep_motion=True) for e in range(each)] for g, name in enumerate(chosen)]
        slow_first = sorted(range(count), key=lambda g: (-min(rows[chosen[g]]['pieces'] // 40, 2), -rows[chosen[g]]['before_s']))  # Physics takes longest in large piles; begun last, those tries leave the other slots empty at the end.
        steps = play_steps([e for g in slow_first for e in groups[g]], known, [(client, dict(info, slots=min(info['slots'], number('SLOTS', 18))))], learning, renders, NOISE, keep=True, most=32, hold=number('HOLD', .8), most_busy=number('MOST_BUSY', 300.) or None, most_withdrawn=int(.03 * count * each))
        return dict(update=update, at=time.strftime('%H:%M:%S'), began=now, chosen=chosen, rows=rows, fresh=fresh, groups=groups, steps=steps, clock=None, busy=renders.busy, alone=None)

    def advance(played):
        """One round of its play; true if it decided something."""
        policy.model.picture_features = None
        try:
            return next(played['steps'])
        except StopIteration as end:
            played['clock'] = end.value
            return False

    def make_way(most):
        """Matt's simulator has right of way: while he plays, this waits, at most ``most`` seconds at a time."""
        began = time.time()
        while time.time() - began < most:
            try:
                wanted = json.loads((ROOT / 'play/worker/wanted.json').read_text())
                if time.time() - wanted['at'] > 15 or wanted['idle_s'] > 30:
                    break
            except (OSError, ValueError, KeyError):
                break
            time.sleep(.5)
        waited['s'] += time.time() - began
    waited = dict(s=0.)

    def meanwhile():
        """Between two pieces of learning: the next cycle's tries go on, as long as some wait for a decision, at most two batches."""
        make_way(600)
        if coming is not None and coming['clock'] is None:
            began, decided = time.time(), 0
            while coming['clock'] is None and decided < 2 and time.time() - began < 4:
                if advance(coming):
                    decided += 1
                elif time.time() - began > .4 and not renders.pending:
                    break

    coming = state = None  # The state read at the beginning: 3.5 GB that nobody needs any more.
    gc.collect()
    try:
        import psutil
        while update < number('UPDATES', 1) and (coming or not (out / 'STOP').exists()) and not (W / 'THERMAL-STOP').exists():  # A cycle whose tries have begun is finished.
            swap_before = swapped()  # Only logged: swapping no longer ends the run (Matt, Dec 29 ~17:45Z).
            update += 1
            again, kept_play = None, out / 'played.pt'
            found = torch.load(kept_play, map_location='cpu', weights_only=False) if coming is None and kept_play.exists() else None
            if found and found['update'] == update and found['after'] == identity():  # Played already with these very weights; the learning after it broke off.
                chosen, rows, groups, kinds, values, now, row = (found[key] for key in ('chosen', 'rows', 'groups', 'kinds', 'values', 'began', 'row'))
                tasks.used, tasks.level, tasks.tries = Counter(found['tasks']['used']), dict(found['tasks']['level']), {k: list(v) for k, v in found['tasks']['tries'].items()}
                tasks.planned = [name for name in tasks.planned if name not in chosen]
                row['learned_later'], held, after_play, found = True, {}, time.time(), None
                say('learns from the saved tries of cycle', update)
            else:
                played = coming or begin(update)
                coming = None
                chosen, rows, groups, fresh, busy, now = (played[key] for key in ('chosen', 'rows', 'groups', 'fresh', 'busy', 'began'))
                row = dict(update=update, at=played['at'], ahead=dict(decisions=sum(len(e.decisions) for group in groups for e in group), tries_over=sum(e.outcome is not None for group in groups for e in group)))
                share_of_gpu(None)
                while played['clock'] is None:
                    advance(played)
                    make_way(1.)  # No longer: the server and the tries' own clocks go on.
                clock = played['clock']
                row['play_alone_s'] = round(time.time() - played['alone'], 1) if played['alone'] else None
                held = dict(play=graphics())
                row['deciding_parts'] = {k: round(v, 1) for k, v in sorted(learning.parts.items())}
                learning.parts.clear()
                row.update(collect_s=round(time.time() - now, 1), attempts_an_hour=round(3600 * count * each / clock['wall_s']), play_s=dict(all=round(clock['wall_s'], 1), deciding=round(clock['decide'], 1), waiting_for_pictures_or_physics=round(clock['render_wait'], 1), rendering_in_workers=round((renders.busy - busy) / r.WORKERS, 1)),
                           decisions_made=clock['decisions'], mean_batch=round(clock['decisions'] / max(1, clock['batches']), 1), gpu_busy_in_play=share_of_gpu(clock['wall_s']), wobble_deg=command_wobble(e for group in groups for e in group))
                if not number('OVERLAP', 0):
                    renders.close()
                    renders = None
                after_play = time.time()
                values, kinds = values_of(groups, number('EFFICIENCY', .5), float(os.environ['TIE']) if 'TIE' in os.environ else None)
                for name, group, kind in zip(chosen, groups, kinds):
                    start = rows[name]
                    extra = {k: v for k, v in start.items() if k not in ('name', 'number', 'seed', 'late', 'trajectory', 'kind')}
                    won, states_kept = sum(bool(e.success) for e in group), 0
                    states_wanted = 2 if won <= 3 else 1  # At most two a task (coordinator, Dec 30 13:5xZ, disk). Of failed tries, for the planner's corrections: from another engine build it can't repeat a try, only go on from its states.
                    for k, e in enumerate(group):
                        dump = server / 'states' / f'{e.name}.states'  # Some 90 MB an attempt.
                        if dump.exists():
                            if str((e.outcome or {}).get('error', '')).startswith('withdrawn'):
                                (out / 'attempts/states').mkdir(exist_ok=True)
                                dump.replace(out / 'attempts/states' / dump.name)  # Kept beside the others, for corrections.
                            elif e.success is False and states_kept < states_wanted:
                                states_kept += 1
                            else:
                                dump.unlink()
                        if e.success is not None:
                            shown = [d.get('sample') for d in e.decisions]  # Saving takes them out; learning needs them.
                            r.save(out / 'attempts', e, dict(extra, start=name, number=k, repeat=update, kind=start['kind'], pile=start['trajectory'].split('/')[0], trajectory=start['trajectory'], late=start['late'], group=kind, for_score=False), server, dict(name=f'{out.name} update {update - 1} from {weights}', told={}, noise=NOISE))
                            for d, sample in zip(e.decisions, shown):
                                if sample is not None:
                                    d['sample'] = sample
                    if kind == 'all failed':
                        with (out / 'all-failed.jsonl').open('a') as f:
                            f.write(json.dumps(dict(start, update=update, attempts=[e.name for e in group])) + '\n')
                        if number('LOOP_LESSONS', 0):  # And to the planners, as a play of the loop.
                            from rl_failed import hand_over
                            handed = hand_over(out / 'attempts', [e.name for e in group], os.environ['ENGINE_SHA256'], update, Path(os.environ['LEGO_PLANNER']) / 'loop/plays')
                            row.setdefault('to_the_planners', []).append([name, handed])
                kept_states = sorted((out / 'attempts/states').glob('*.states'), key=lambda p: p.stat().st_mtime)
                room = sum(p.stat().st_size for p in kept_states)
                while kept_states and room > number('STATES_GB', 55) * 1e9:  # The oldest go first; at most 60 GB (agreed Dec 29).
                    room -= kept_states[0].stat().st_size
                    kept_states.pop(0).unlink()
                row['withdrawn'] = [dict(attempt=e.name, task=name, command=rows[name]['command'], pieces=rows[name]['pieces'], after_s=e.outcome['error'].split()[2], furthest=e.outcome.get('furthest'), others=f'{sum(bool(o.success) for o in group)} of {sum(o.success is not None for o in group)}', progress=e.outcome.get('progress')) for name, group in zip(chosen, groups) for e in group if str((e.outcome or {}).get('error', '')).startswith('withdrawn')]
                if len(row['withdrawn']) > .03 * count * each:
                    say('WARNING, update', update, 'more than 3% of the tries were withdrawn:', len(row['withdrawn']))
                row['lost'] = Counter((e.outcome or {}).get('error', 'no outcome')[:80] for group in groups for e in group if e.success is None and not str((e.outcome or {}).get('error', '')).startswith('withdrawn'))
                row.update(states_kept=len(kept_states), states_gb=round(room / 1e9, 1), engine=info.get('engine'))
                hits = [(sum(bool(e.success) for e in group), sum(e.success is not None for e in group)) for group in groups]
                before = [None if (tasks.from_rest(name) if levels else tasks.at[name] == 4) else rows[name]['before_s'] for name in chosen]
                row['start_s'] = dict(median=round(float(np.median([99. if b is None else b for b in before])), 2), from_rest=round(float(np.mean([b is None for b in before])), 3), each=[[name, 'rest' if b is None else round(b, 2), *h] for name, b, h in zip(chosen, before, hits)])
                row['tasks'] = dict(new=fresh, seen_before=len(chosen) - fresh, moved=tasks.record(chosen, hits), distance=None if levels else {group: LADDER[at] for group, at in sorted(tasks.level.items())})
                if levels:  # Each kind's starting point from the next starts on, and its tries there: won, of.
                    row['tasks'].update(level=tasks.words())
                    if row['tasks']['moved']:
                        say('STARTING POINT MOVED, update', update, row['tasks']['moved'])
                by = defaultdict(lambda: [0, 0])
                for name, group in zip(chosen, groups):
                    for key in (rows[name]['command'], 'all'):
                        by[key][0] += sum(bool(e.success) for e in group)
                        by[key][1] += sum(e.success is not None for e in group)
                row.update(kinds=dict(Counter(kinds)), success={k: f'{a} of {b}' for k, (a, b) in by.items()}, seconds_of_successes=round(float(np.mean([e.outcome['episode_s'] for group in groups for e in group if e.success] or [0])), 2))
                write = time.time()
                torch.save(dict(update=update, after=identity(), chosen=chosen, rows=rows, groups=groups, kinds=kinds, values=values, began=now, row=row, tasks=tasks.state()), out / 'played.part')
                (out / 'played.part').replace(kept_play)
                row['tries_saved_s'] = round(time.time() - write, 1)
            say(json.dumps(row))
            again = time.time()
            row['files_s'] = round(again - after_play, 1)
            share_of_gpu(None)
            if number('OVERLAP', 0) and update < number('UPDATES', 1) and not (out / 'STOP').exists():
                coming = begin(update + 1)
            several = bool(number('SEVERAL', 0))  # Several steps on the same tries (rl-plan.md). The rate is then the learner's own from cycle to cycle.
            if 'RL_RATE' in os.environ and not (several and update > 1):  # A halved rate holds for that update alone; a new run doesn't look for a rate of its own either.
                learner.rates, learner.most_outside = (), number("MOST_OUTSIDE", .2)
                for group in learner.optimizer.param_groups:
                    group['lr'] = float(os.environ['RL_RATE'])
            learner.use_stored, learner.between = bool(number('OVERLAP', 0)), meanwhile
            rl_update.advantages = lambda _: (values, sum(kind == 'mixed' for kind in kinds))  # The learner asks this one place what each episode is worth.
            if several:
                found = learner.several(groups, NOISE, passes=number('PASSES', 3), parts=number('PARTS', 4), enough=number('ENOUGH', .15), too_far=number('MOST_OUTSIDE', .2),
                                        least=number('LEAST_CHANGE', 0.) or None, most_apart=number('MOST_APART', 0.) or None)
                if learner.left_out:  # Whole, to find out what was wrong with them.
                    torch.save(learner.left_out, out / f'left-out-{update}.pt')
                    learner.left_out = []
                if found['applied'] and found['ratio_outside_clip'] < number('ROOM', .08) and learner.optimizer.param_groups[0]['lr'] < 4e-6:  # Room left: twice the rate from the next cycle on.
                    for group in learner.optimizer.param_groups:
                        group['lr'] *= 2
                found['next_learning_rate'] = learner.optimizer.param_groups[0]['lr']
            else:
                found = learner.update(groups, NOISE)
            row.update({k: (round(v, 9 if 'rate' in k else 6) if isinstance(v, float) else v) for k, v in found.items() if k not in ('tried', 'rates')}, learn_s=round(time.time() - again, 1), gpu_busy_in_learning=share_of_gpu(time.time() - again), sft=sft.last)
            if not row.get('applied'):
                say('WARNING, update', update, 'NOT APPLIED:', row.get('why') or 'undone')
            follow()
            learner.at_step = None  # Copies of the weights and the optimizer from before the step.
            needed = {id(d) for d, _ in learner.last_rows} if several else set()  # To see how far the lessons move the same decisions.
            for group in groups:  # Learned from; the pictures of 160 tries take some 3 GB.
                for e in group:
                    for d in e.decisions:
                        if id(d) not in needed:
                            d.pop('sample', None)
                            d.pop('latents', None)
            gc.collect()
            held.update(learning=graphics())
            if number('PANEL_BETWEEN', 1):  # Whether the RL step or the lessons take closing and turning away.
                with torch.no_grad():
                    row['panel_after_rl'] = sft.mix.panel(learning.decide)
            if number('SFT_STEPS', 0):
                between = learner.now_probs(NOISE) if several and learner.last_rows else None  # RL against lessons, on the same decisions and scale.
                row['burst'] = burst(number('SFT_STEPS', 0))
                if between is not None:
                    row['lessons_moved'] = learner.moved_since(between, NOISE)
            learner.last_rows = []
            for group in groups:
                for e in group:
                    for d in e.decisions:
                        d.pop('sample', None)
                        d.pop('latents', None)
            held.update(lessons=graphics())
            def look():
                """The panels of closing and turning, for the weights and their running mean, and the guard."""
                row['panel'] = sft.mix.panel(learning.decide)
                steps_drawn = max(1, sft.mix.tally.pop('steps', 1))
                row['drawn_a_step'] = {key: round(value / steps_drawn, 2) for key, value in sorted(sft.mix.tally.items())}
                sft.mix.tally.clear()
                row['one_own_correction_drawn_at_most'] = max(sft.drawn_most.values(), default=0)  # Since the run last began.
                # The guard asked for by the coordinator (Dec 29): turn-mix-7 has .80 and .348; the run that lost its whole grasps .775 and .258 after ten updates.
                learned = {key: p.detach().clone() for key, p in learns.items()}
                try:
                    for key, p in learns.items():
                        p.copy_(mean[key])
                    row['panel_mean'] = sft.mix.panel(learning.decide)
                finally:
                    for key, p in learns.items():
                        p.copy_(learned[key])
                    del learned
                if row['panel']['closes_on_time'] < .75 or row['panel']['turn_share'] < .28:  # The raw weights swing with the lessons: only a word.
                    say('note, update', update, 'the panel of the raw weights is low:', json.dumps(row['panel']))
                low = lambda found: found['closes_on_time'] < number('LEAST_CLOSING', .74) or found['turn_share'] < number('LEAST_TURN', .30)
                earlier = [json.loads(line).get('panel_mean') for line in log.read_text().splitlines()[-1:]] if log.exists() else []
                if low(row['panel_mean']) or number('HOLD_AT_ONCE', 0) and low(row['panel']):
                    say('WARNING, update', update, 'the panel is low:', json.dumps(dict(mean=row['panel_mean'], raw=row['panel'])))
                    if number('HOLD_AT_ONCE', 0) or earlier and earlier[0] and low(earlier[0]):
                        say('HELD: the panel is low', '' if number('HOLD_AT_ONCE', 0) else 'for the second update running')
                        (W / 'rl-HOLD').touch()
                        (out / 'STOP').touch()

            if update % number('PANEL_EVERY', 1) == 0 or update == number('UPDATES', 1):
                with torch.no_grad():
                    look()
            held.update(panel=graphics())
            row['graphics_held_gb'], row['footprint_gb'] = held, round(sft.loader.pool.watch.data['peak_with_parent_bytes'] / 1e9, 1)
            row['made_way_for_matt_s'], waited['s'] = round(waited['s'], 1), 0.
            row.update(noise=NOISE, mix=os.environ.get('MIX'))
            if coming:
                coming['alone'] = time.time()
            before_saving = time.time()
            save(f'weights-{update}' if update % number('KEEP', 5) == 0 or update in (3, 6) or update == number('UPDATES', 1) else None)
            kept_play.unlink(missing_ok=True)
            row.update(saving_s=round(time.time() - before_saving, 1), update_s=round(time.time() - now, 1), graphics_gb=round(torch.mps.driver_allocated_memory() / 1e9, 1), swap_gb=round(psutil.swap_memory().used / 1e9, 2), **{key: round((value - swap_before[key]) / 1e9, 2) for key, value in swapped().items()}, memory_free_percent=round(100 - psutil.virtual_memory().percent))
            with log.open('a') as f:
                f.write(json.dumps(row) + '\n')
            if number('TIDY', 0):  # Learned from and logged: the recordings go, but one try of two starts and what the planners got (262ce8a1, Jan 1 21:33Z). attempts.jsonl stays.
                keep = {groups[g][0].name for g in range(min(2, len(groups)))} | {name for _, handed in row.get('to_the_planners', []) for name in handed}
                for part in ('motion', 'decisions', 'states'):
                    for file in (out / 'attempts' / part).glob(f'u{update}-*'):
                        if file.name.split('.')[0] not in keep:
                            file.unlink()
            say(json.dumps(row))
    finally:
        client.empty()
        if renders:
            renders.close()
        sft.close()
    say('ENDED after update', update)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]))
