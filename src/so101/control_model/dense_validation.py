"""Fixed held-out wrist tensors, built by the training dataset and kept only in memory."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from so101.sft_view import HORIZON, JOINTS
from so101.trajectory_data import decode_actions

from .files import read, write

WINDOWS = 4  # Most windows scored from one recording.
BATCH = 32


def spread(frames, middle=None, most=WINDOWS, apart=HORIZON):
    """Positions in sorted ``frames`` at least ``apart`` frames from each other, always with ``middle`` if given."""
    if middle is None:
        chosen = [0]
        for i in range(1, len(frames)):
            if frames[i] >= frames[chosen[-1]] + apart:
                chosen.append(i)
        return chosen if len(chosen) <= most else [chosen[round(i)] for i in np.linspace(0, len(chosen) - 1, most)]
    before, after = [], []
    last = frames[middle]
    for i in range(middle - 1, -1, -1):
        if frames[i] <= last - apart:
            before.insert(0, i)
            last = frames[i]
    last = frames[middle]
    for i in range(middle + 1, len(frames)):
        if frames[i] >= last + apart:
            after.append(i)
            last = frames[i]
    others = before + after
    if len(others) > most - 1:
        others = [others[round(i)] for i in np.linspace(0, len(others) - 1, most - 1)]
    return sorted([middle, *others])


def summarize(components, commands):
    """Mean losses over windows, over each command's windows, and the mean of the commands' action losses."""
    def mean(rows):
        return {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}

    by_command = {}
    for command in sorted(set(commands)):
        own = [row for row, name in zip(components, commands, strict=True) if name == command]
        by_command[command] = {'n': len(own), **mean(own)}
    return {'n_windows': len(components), 'components': mean(components), 'by_command': by_command,
            'score': float(np.mean([row['action_loss'] for row in by_command.values()]))}


def action_error(errors, commands, sampled=None):
    """Mean absolute error of sampled actions. Arm joints are in degrees, the gripper in percent of its range.

    ``errors`` is [window, step, joint]. Independent of normalization, so runs with different statistics compare.
    With the ``sampled`` actions it also reports how far the arm joints jump from one step to the next.
    """
    errors, commands = np.asarray(errors, float), np.asarray(commands)
    by_command = {}
    for name in sorted(set(commands)):
        own = errors[commands == name]
        by_command[str(name)] = {'n': len(own), 'arm_degrees': float(own[..., :5].mean()), 'first_15_degrees': float(own[:, :15, :5].mean()),
                                 **({} if sampled is None else {'change_per_step': float(np.abs(np.diff(sampled[commands == name, :, :5], axis=1)).mean())}),
                                 **dict(zip(JOINTS, own.mean((0, 1)).tolist()))}
    overall = [key for key in ('arm_degrees', 'first_15_degrees', 'change_per_step') if key in by_command[str(commands[0])]]
    return {**{key: float(np.mean([row[key] for row in by_command.values()])) for key in overall}, 'by_command': by_command}


def by_view(errors, members, commands, seen):
    """The arm's error of grasp windows that begin before the piece is well in view, and from then on. ``seen``: ``{recording id: first such frame, or None}``."""
    sides = {'before': [], 'seen': []}
    for row, member, command in zip(np.asarray(errors, float)[..., :5].mean((1, 2)), members, commands, strict=True):
        if command == 'grasp':
            first = seen[member['id'].split(':')[0]]
            sides['before' if first is None or member['source_frame'] < first else 'seen'].append(row)
    return {side: {'n': len(rows), 'arm_degrees': float(np.mean(rows)) if rows else None} for side, rows in sides.items()}


def baseline_errors(batch, statistics):
    """[window, step, joint] error, as from ``sampled_actions``, of three guesses that need no policy."""
    def units(value, kind):
        return value.numpy() * np.asarray(statistics[f'{kind}_std']) + np.asarray(statistics[f'{kind}_mean'])

    last = units(batch['history_action'][:, -1], 'action')
    actions = decode_actions(batch['actions'][..., :6].numpy(), last, statistics)
    now, before = (units(batch['history_state'][:, i], 'state')[:, None] for i in (-1, -2))
    guesses = {'hold still': now, 'repeat last command': last[:, None],
               'keep last velocity': now + np.arange(actions.shape[1])[None, :, None] * (now - before)}
    return {name: np.abs(actions - guess) for name, guess in guesses.items()}


class DenseValidationPanel:
    def __init__(self, dataset, provider, output, seed, collection):
        self.ds, self.provider, self.out, self.seed = dataset, provider, output, seed
        self.cache, self.members, self.commands, self.set_id, self.previous = [], [], [], None, None
        self.pending = dict(dataset.view.report['unavailable_validation_only'])
        history = output / 'validation_history.json'
        self.history = read(history) if history.exists() else []
        self.begin = time.monotonic()

    def build(self):
        """Render the windows, once. Writes nothing."""
        report, by = self.ds.view.report, {}
        later = set(report.get('validation_piles', {}).values())
        for index, (episode, offset) in enumerate(self.ds.samples):
            by.setdefault(self.ds.episodes[episode][1]['recording_id'], []).append((index, episode, offset))
        for ident in sorted(by):
            samples, recording = by[ident], report['recordings'][ident]
            frames = [self.ds.episodes[episode][2][offset]['source_frame'] for _, episode, offset in samples]
            order = sorted(range(len(samples)), key=frames.__getitem__)
            # The original panel scored the middle window of each of its recordings, seeded by the recording alone.
            middle = None if recording['pile_sha256'] in later else order.index(len(samples) // 2)
            for position in spread([frames[i] for i in order], middle):
                index, episode, offset = samples[order[position]]
                _, e, rows = self.ds.episodes[episode]
                name = ident if position == middle else f"{ident}:{rows[offset]['source_frame']}"
                seed = int(hashlib.sha256((str(self.seed) + name).encode()).hexdigest()[:8], 16)
                np.random.seed(seed)
                self.cache.append((self.ds[index], seed))
                self.members.append({'id': name, 'recording': e['recording_sha256'], 'source_frame': rows[offset]['source_frame'],
                                     'history_frames': [x['source_frame'] for x in self.provider.images], 'tick': rows[offset]['tick'],
                                     'seed': seed, 'original_grade': e['original_grade'], 'original': position == middle})
                self.commands.append(recording['command'])
            print('validation_member', ident, flush=True)
        self.provider.close()
        assert self.members

    def _materialize(self, mode):
        self.build()
        protocol = {'version': 'simulated-signed-command-all-actions-v4', 'members': self.members,
                    'normalization': self.ds.normalization(), 'depth_mode': mode}
        self.set_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        write(self.out / 'validation_set.json', {'id': self.set_id, **protocol, 'unavailable': self.pending})

    def sampled_actions(self, policy, config, device, mode, coeffs, draw=0, hide_past=False):
        """The action chunks the policy would run and the recorded ones, [window, step, joint] in policy units."""
        from so101.train_entity_sim import supervised_batch_losses  # Import cycle.

        statistics, sampled, recorded = self.ds.normalization(), [], []
        for low in range(0, len(self.cache), BATCH):
            samples, seeds = zip(*self.cache[low:low + BATCH])
            batch = default_collate(list(samples))
            if hide_past:
                batch['hide_past'] = torch.ones(len(samples), dtype=torch.bool)
            chosen = supervised_batch_losses(policy, batch, config, device, mode, False, 1., *coeffs, micro_batch_size=BATCH,
                                             window_seeds=[(s + 1000003 * draw) & 0x7fffffff if draw else s for s in seeds], sample_actions=True)
            last = batch['history_action'].numpy()[:, -1] * statistics['action_std'] + statistics['action_mean']
            sampled.append(decode_actions(chosen.float().cpu().numpy(), last, statistics))
            recorded.append(decode_actions(batch['actions'].numpy()[..., :6], last, statistics))
        return np.concatenate(sampled), np.concatenate(recorded)

    def forget_last(self):
        """Take the last scoring out of the history: it was of other weights than the run's own."""
        self.history.pop()
        write(self.out / 'validation_history.json', self.history)

    def evaluate(self, policy, config, device, mode, coeffs, step, first_step, samples_seen=None):
        from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses  # Import cycle.

        torch.mps.synchronize()
        start = time.monotonic()
        steps = step - first_step if self.previous is None else step - self.previous
        train_s = start - self.begin
        cold = self.set_id is None
        with isolated_evaluation(policy, device), torch.no_grad():
            if cold:
                self._materialize(mode)
            torch.mps.synchronize()
            ready = time.monotonic()
            components = []
            for low in range(0, len(self.cache), BATCH):
                samples, seeds = zip(*self.cache[low:low + BATCH])
                losses = supervised_batch_losses(policy, default_collate(list(samples)), config, device, mode, False, 1., *coeffs,
                                                 micro_batch_size=BATCH, window_seeds=seeds)
                components += [{k: float(x) for k, x in row.items()} for row in losses]
            assert all(np.isfinite(x) for row in components for x in row.values())
            torch.mps.synchronize()
            sampling = time.monotonic()
            sampled, recorded = self.sampled_actions(policy, config, device, mode, coeffs)
            assert np.isfinite(sampled).all()
            hidden = None
            if getattr(config, 'hideable_past', False):  # How much the policy leans on what the arm did before.
                hidden = self.sampled_actions(policy, config, device, mode, coeffs, hide_past=True)[0]
                assert np.isfinite(hidden).all()
        elapsed = time.monotonic() - start
        groups = {}
        for name, wanted in (('original', True), ('added', False)):
            chosen = [i for i, member in enumerate(self.members) if member['original'] is wanted]
            if chosen:
                groups[name] = {'n_recordings': len({self.members[i]['recording'] for i in chosen}),
                                **summarize([components[i] for i in chosen], [self.commands[i] for i in chosen])}
        result = {'step': step, 'samples_seen': samples_seen, **summarize(components, self.commands), 'groups': groups,
                  'action_error': action_error(np.abs(sampled - recorded), self.commands, sampled), 'action_error_wall_s': time.monotonic() - sampling,
                  'set_id': self.set_id, 'n_trajectories': len({m['recording'] for m in self.members}), 'n_poses': len(self.cache),
                  'validation_wall_s': elapsed, 'train_wall_s': train_s, 'n_train_steps': steps,
                  'overhead_fraction': elapsed / (elapsed + train_s), 'materialization_wall_s': ready - start,
                  'kind': 'cold_materialization' if cold else 'warm_ram_reuse', 'rollout_behavior_measured': False}
        result['windows'] = np.abs(sampled - recorded)[..., :5].mean((1, 2)).round(3).tolist()  # In the order of validation_set.json.
        if (seen := getattr(self, 'seen_frames', None)) is not None:
            result['grasps_by_view'] = by_view(np.abs(sampled - recorded), self.members, self.commands, seen)
        if hidden is not None:
            result['action_error_past_hidden'] = action_error(np.abs(hidden - recorded), self.commands, hidden)
        result['mean_loss'] = result['components']['loss']
        self.history.append(result)
        write(self.out / 'validation_history.json', self.history)
        self.begin = time.monotonic()
        self.previous = step
        return result
