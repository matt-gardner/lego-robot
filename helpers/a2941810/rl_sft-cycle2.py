"""RL on the model's own attempts together with the planner's answers, in one update (Matt, Dec 29 15:23Z). Version 1.

An update: STARTS starts (16) x EACH tries (8) from the list, played by the learner's own weights with a little noise.
  mixed groups: success, and among the successes less time and smoother;  all succeeded: time and smoothness only;  all failed: a line in all-failed.jsonl, for the planner to correct.
  In the same step the SFT loss (plan, box, depth, mask), pictures rendered live: ordinary recordings and corrections, half of those from the newest attempts.
The encoder stands still, as in turn-mix; the parts turn-mix taught learn. The mask head has its own optimizer. Every attempt is saved like those of a dagger round, so it can be corrected.

usage: rl_sft.py OUT SERVER STARTS.json     continues from OUT/state.pt; OUT/STOP ends it after the update.
Environment: WEIGHTS (below outputs), HEAD (mask_head.pt), RECORDINGS (data folder of the starts), CORRECTIONS (set), UPDATES, STARTS_EACH=16, EACH=8, RATES, SFT_SHARE, EFFICIENCY, SFT_BATCHES."""
from collections import Counter, defaultdict
import json
import os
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
from so101.rollout_policy import BatchPolicy, Episode, Known, Renders, command_wobble, play
from so101.policy_trial import start_tick
from so101.trajectory_data import load_trajectory

ROOT, number, say = Path(os.environ['LEGO_ROOT']), lambda name, usual: type(usual)(os.environ.get(name, usual)), r.say
DATA, NOISE = ROOT / 'data', .1
RENDERER = {'samples': 256}


class Timed(BatchPolicy):
    """Where the time of a decision goes: preparing the inputs (collating, words, copying to the GPU), the pictures and the prefix together with the ten denoising steps."""
    parts = Counter()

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
        snapshot = Snapshot(ordinary)

        def make(root, excluded=()):
            found = EntityTrajectoryDataset(root, 50, 4, 4, normalization=normalization, excluded_sources=excluded, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
            found.target_mask, found.blind_grasps = True, blind
            return found
        excluded = tuple(snapshot.view.split['validation'])
        self.loader = NativeRolling(snapshot, make(snapshot.root, excluded), dict(pile_consumed_cursor=seed * 5000, steps=[]), lambda root: make(root, excluded), workers=2, ahead=48, renderer=RENDERER, off_path=.5, follow=False)
        self.loader.pool.watch.reserve = 0
        self.corrections = CorrectionBatches(DATA / f'corrections/{corrections}/sft', make, seed=seed, at_decision=.5, groups=2, newest=number('NEWEST', .7), workers=2, renderer=RENDERER)
        self.barred = set(json.loads((W / 'barred-piles.json').read_text())['barred'])
        self.entries = self.corrections.snapshot.view.report['recordings']
        wrong = {row['trajectory'].split('/')[0] for rid, row in self.entries.items() if self.corrections.snapshot.view.report['corrections'][rid].get('newest') == 'rl1'} & self.barred
        assert not wrong, ('barred piles among the new corrections', sorted(wrong)[:4])
        self.last = {}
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

    def loss(self):
        total, parts, began, waited = 0., defaultdict(list), time.time(), 0.
        self.masks.zero_grad()
        for k in range(self.count):
            for name, draw in (('ordinary', lambda: self.loader.get_batch(self.sizes[0])[0]), ('corrections', lambda: self.corrected())):
                now = time.time()
                batch = draw()
                waited += time.time() - now
                share = self.sizes[name == 'corrections'] / sum(self.sizes) / self.count
                losses = trainer.supervised_batch_losses(self.policy, batch, self.config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=8, accumulate_gradients=True, loss_scale=share, depth=(.02, .8, 1., 1.))[0]
                if name == 'ordinary':
                    self.loader.committed(self.sizes[0])
                total = total + share * losses['loss'].detach()
                for key in ('action_loss', 'mask_loss', 'box_loss', 'depth_loss'):
                    parts[f'{name} {key[:-5]}'].append(float(losses[key]))
        self.masks.step()
        self.last = dict({key: round(float(np.mean(value)), 4) for key, value in parts.items()}, sft_took_s=round(time.time() - began, 1), waited_for_pictures_s=round(waited, 1))
        return total

    def close(self):
        self.over = True
        self.filler.join(60)
        self.loader.close()
        self.corrections.close()


def open_encoder(policy, count):
    """The last ``count`` layers of the image encoder and the connector learn, as in clean-corrections (decided Dec 29 15:35Z). The checkpoint keeps them open: full precision, and the input of the first of them asks for a gradient. 0: the encoder stands still."""
    if not count:
        return {}
    from so101.control_model.image_parts import image_parts
    assert policy.model.open_image_layers == count, 'the checkpoint holds other layers open'
    own = image_parts(policy.model, count)
    for p in own.values():
        assert p.dtype == torch.float32
        p.requires_grad_(True)
    return own


def values_of(groups, weight):
    """Per episode what it teaches. Success against its group in units of the group's spread; among the successes of a group time and smoothness, each against the mean of those, up to ``weight``."""
    values, kinds = [], []
    for group in groups:
        success = np.array([bool(e.success) for e in group], float)
        known = np.array([e.success is not None for e in group])
        value, won = np.zeros(len(group)), known & (success > 0)
        share = success[known].mean() if known.any() else 0.
        kinds.append('error' if not known.any() else 'mixed' if 0 < share < 1 else 'all succeeded' if share else 'all failed')
        if kinds[-1] == 'mixed':
            value[known] = (success[known] - share) / success[known].std()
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
    learner = rl_update.Learner(learns.values(), lambda samples: policy.model._rl_velocity_function(learning.observation(samples)), sft.loss, 1e-6, most_change=.5, batch=number('BATCH', 8), device='mps',
                                sft_share=number('SFT_SHARE', 1.), most_decisions=number('DECISIONS', 6), seed=seed, tries=4, rates=tuple(map(float, os.environ.get('RATES', '1e-6 3e-6').split())))
    if state:
        learner.restore(state['learner'])
        if 'RL_RATE' in os.environ:
            for group in learner.optimizer.param_groups:
                group['lr'] = float(os.environ['RL_RATE'])
    renders = Renders(r.WORKERS, config, normalization, kept=6, errors=Errors())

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
    asked, rows, known, used = json.loads(asked_file.read_text()) if asked_file.exists() else {}, {}, {}, Counter(state['used'] if state else {})

    level = dict(state.get('level', {})) if state else {}  # How far back each task starts now: 0 as listed; see DISTANCES.
    DISTANCES = {-1: 1.5, 1: 4., 2: 6., 3: None}  # Seconds before the phase of the list; None: from where the recording begins.

    def name_of(base):
        return f"{base}@{level[base]}" if level.get(base) else base

    def variant(base, wanted):
        """The task from another distance, or None where the recording doesn't reach."""
        row, before = rows[base], DISTANCES[wanted]
        trajectory = load_trajectory(recordings / 'trajectories' / row['trajectory'])
        late = dict(row['late'], offset_s=-before) if before else dict(phase=str(trajectory['tick_phase'][0]), offset_s=.034, occurrence=0)
        try:
            tick = start_tick(trajectory, **late)
            if start_tick(trajectory, **row['late']) <= tick and wanted > 0:
                return None
        except ValueError:
            return None
        return dict(row, name=f'{base}@{wanted}', base=base, late=late)

    def move(base, by):
        """The next visit from further back (all succeeded) or closer (all failed), if the recording has that; else as it is."""
        wanted = max(-1, min(3, level.get(base, 0) + by))
        while wanted and wanted <= 3 and wanted != level.get(base, 0):
            row = rows.get(f'{base}@{wanted}') or variant(base, wanted)
            if row and not asked.get(row['name'], '').startswith('refused'):
                rows[row['name']] = row
                if row['name'] not in asked:
                    client.add(row['name'], row['trajectory'], row['late'])
                    asked[row['name']] = 'asked'
                level[base] = wanted
                used[base] = 0
                return True
            if by < 0:
                return False
            wanted += 1
        if not wanted:
            level[base], used[base] = 0, 0
            return True
        return False

    def take_in():
        """New lines of the list are asked for, answers taken; so the list may grow while this runs."""
        for row in json.loads(listed.read_text()):
            if row['name'] in rows:
                continue
            assert row.get('use') == 'training' and row['trajectory'].split('/')[0] not in barred, ('not allowed', row['name'])
            rows[row['name']] = row
            if row['name'] not in asked:
                client.add(row['name'], row['trajectory'], row['late'])
                asked[row['name']] = 'asked'
            if level.get(row['name']):  # After a restart, perhaps on another server.
                made = variant(row['name'], level[row['name']])
                rows[made['name']] = made
                if made['name'] not in asked:
                    client.add(made['name'], made['trajectory'], made['late'])
                    asked[made['name']] = 'asked'
        for answer in client.prepared():
            asked[answer['start']] = 'ready' if answer.get('ready') else 'refused: ' + answer['refused']
        asked_file.write_text(json.dumps(asked))
        for name in rows:
            if asked.get(name) == 'ready' and name not in known:
                trajectory = load_trajectory(recordings / 'trajectories' / rows[name]['trajectory'])
                known[name] = Known(trajectory.folder, trajectory.joint_limits)
        for base in [base for base, at in level.items() if at and asked.get(name_of(base), '').startswith('refused')]:
            level[base] = 0  # The server found that it doesn't work from there.
        return [base for base in rows if 'base' not in rows[base] and name_of(base) in known]

    update, began, count, each = state['update'] if state else 0, int(time.time()), number('STARTS_EACH', 16), number('EACH', 8)
    log = out / 'log.jsonl'

    first = {id(p) for key, p in learns.items() if 'vision_model' in key or 'connector' in key}
    lessons = torch.optim.AdamW([dict(params=[p for p in learns.values() if (id(p) in first) == own], lr=rate) for own, rate in ((False, number('SFT_RATE', 1e-5)), (True, number('IMAGE_RATE', 3e-6))) if own is False or first], weight_decay=1e-10)
    if state and state.get('lessons'):
        lessons.load_state_dict(state['lessons'])

    def burst(steps):
        """The planner's answers alone, a few steps with an optimizer of their own, before the next attempts are played: in the update itself they get one batch and a rate made for RL."""
        began, found = time.time(), []
        for _ in range(steps):
            lessons.zero_grad(set_to_none=True)
            sft.loss()
            size = float(torch.nn.utils.clip_grad_norm_(list(learns.values()), 10.))
            if not np.isfinite(size):
                raise FloatingPointError('the gradient of a lesson is not finite')
            lessons.step()
            found.append(dict(sft.last, gradient=size))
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
        torch.save(dict(update=update, learned=learned, learner=learner.state(), masks=masks.state(), lessons=lessons.state_dict(), used=dict(used), level=level, start=weights), out / 'state.part')
        (out / 'state.part').replace(state_file)
        if name:
            source = json.loads((ROOT / 'outputs' / weights / 'metadata.json').read_text())['source_checkpoint']
            save_entity_checkpoint(out / name, policy, config, source, normalization, exist_ok=True)

    try:
        while update < number('UPDATES', 1) and not (out / 'STOP').exists() and not (W / 'THERMAL-STOP').exists():
            update += 1
            row, now = dict(update=update, at=time.strftime('%H:%M:%S')), time.time()
            while len(ready := take_in()) < count:
                assert time.time() - now < 1200, f'only {len(ready)} starts are ready'
                time.sleep(2)
            rng = np.random.default_rng([seed, update])
            order = sorted(rng.permutation(len(ready)), key=lambda i: used[ready[i]])[:count]  # Those played least come first.
            bases = [ready[i] for i in order]
            used.update(bases)
            chosen = [name_of(base) for base in bases]
            groups = [[Episode(f'u{update}-{g}-{e}-{began}', name, seed=int(np.random.SeedSequence([seed, update, g, e]).generate_state(1)[0]), keep_motion=True) for e in range(each)] for g, name in enumerate(chosen)]
            masks_were, policy.model.picture_features, busy = None, None, renders.busy
            share_of_gpu(None)
            clock = play([e for group in groups for e in group], known, [(client, dict(info, slots=min(info['slots'], number('SLOTS', 18))))], learning, renders, NOISE, keep=True, most=32, hold=number('HOLD', .8))
            row['deciding_parts'] = {k: round(v, 1) for k, v in sorted(learning.parts.items())}
            learning.parts.clear()
            row.update(collect_s=round(time.time() - now, 1), attempts_an_hour=round(3600 * count * each / clock['wall_s']), play_s=dict(all=round(clock['wall_s'], 1), deciding=round(clock['decide'], 1), waiting_for_pictures_or_physics=round(clock['render_wait'], 1), rendering_in_workers=round((renders.busy - busy) / r.WORKERS, 1)),
                       decisions_made=clock['decisions'], mean_batch=round(clock['decisions'] / max(1, clock['batches']), 1), gpu_busy_in_play=share_of_gpu(clock['wall_s']), wobble_deg=command_wobble(e for group in groups for e in group))
            after_play = time.time()
            values, kinds = values_of(groups, number('EFFICIENCY', .5))
            for name, group, kind in zip(chosen, groups, kinds):
                start = rows[name]
                extra = {k: v for k, v in start.items() if k not in ('name', 'number', 'seed', 'late', 'trajectory', 'kind')}
                for k, e in enumerate(group):
                    dump = server / 'states' / f'{e.name}.states'  # Some 90 MB an attempt: kept only where the planner is to correct, two of a group.
                    if dump.exists() and (kind != 'all failed' or k > 1):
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
            before = [None if level.get(base) == 3 else -rows[name]['late']['offset_s'] for base, name in zip(bases, chosen)]
            row['start_s'] = dict(median=round(float(np.median([99. if b is None else b for b in before])), 2), from_rest=round(float(np.mean([b is None for b in before])), 3), each=[[name, 'rest' if b is None else round(b, 2), sum(bool(e.success) for e in group), sum(e.success is not None for e in group)] for name, b, group in zip(chosen, before, groups)])
            row['moved'] = dict(Counter({1: 'earlier', -1: 'later'}[by] for base, kind in zip(bases, kinds) for by in [dict([('all succeeded', 1), ('all failed', -1)]).get(kind)] if by and move(base, by)))
            by = defaultdict(lambda: [0, 0])
            for name, group in zip(chosen, groups):
                for key in (rows[name]['command'], 'all'):
                    by[key][0] += sum(bool(e.success) for e in group)
                    by[key][1] += sum(e.success is not None for e in group)
            row.update(kinds=dict(Counter(kinds)), success={k: f'{a} of {b}' for k, (a, b) in by.items()}, seconds_of_successes=round(float(np.mean([e.outcome['episode_s'] for group in groups for e in group if e.success] or [0])), 2))
            say(json.dumps(row))
            again = time.time()
            row['files_s'] = round(again - after_play, 1)
            share_of_gpu(None)
            rl_update.advantages = lambda _: (values, sum(kind == 'mixed' for kind in kinds))  # The learner asks this one place what each episode is worth.
            row.update({k: (round(v, 6) if isinstance(v, float) else v) for k, v in learner.update(groups, NOISE).items() if k not in ('tried', 'rates')}, learn_s=round(time.time() - again, 1), gpu_busy_in_learning=share_of_gpu(time.time() - again), sft=sft.last)
            if number('SFT_STEPS', 0):
                row['burst'] = burst(number('SFT_STEPS', 0))
            before_saving = time.time()
            save(f'weights-{update}' if update % number('KEEP', 5) == 0 or update == number('UPDATES', 1) else None)
            row.update(saving_s=round(time.time() - before_saving, 1), update_s=round(time.time() - now, 1), graphics_gb=round(torch.mps.driver_allocated_memory() / 1e9, 1), swap_gb=round(r.psutil.swap_memory().used / 1e9, 2))
            with log.open('a') as f:
                f.write(json.dumps(row) + '\n')
            say(json.dumps(row))
    finally:
        client.empty()
        renders.close()
        sft.close()
    say('ENDED after update', update)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]))
