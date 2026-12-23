"""Fixed held-out wrist tensors, built by the training dataset and kept only in memory."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from .files import read, write


class DenseValidationPanel:
    def __init__(self, dataset, provider, output, seed, collection):
        self.ds, self.provider, self.out, self.seed = dataset, provider, output, seed
        self.cache, self.members, self.commands, self.set_id, self.previous = [], [], [], None, None
        self.pending = dict(dataset.view.report['unavailable_validation_only'])
        history = output / 'validation_history.json'
        self.history = read(history) if history.exists() else []
        self.begin = time.monotonic()

    def _materialize(self, mode):
        by = {}
        for index, (episode, offset) in enumerate(self.ds.samples):
            by.setdefault(self.ds.episodes[episode][1]['recording_id'], []).append((index, episode, offset))
        for ident in sorted(by):
            index, episode, offset = by[ident][len(by[ident]) // 2]
            _, e, rows = self.ds.episodes[episode]
            seed = int(hashlib.sha256((str(self.seed) + ident).encode()).hexdigest()[:8], 16)
            np.random.seed(seed)
            try:
                batch = default_collate([self.ds[index]])
            except ValueError as error:
                if not str(error).startswith('texture mapping not supported:'):
                    raise
                self.pending[ident] = str(error)
                continue
            self.members.append({'id': ident, 'recording': e['recording_sha256'], 'source_frame': rows[offset]['source_frame'],
                                 'history_frames': [x['source_frame'] for x in self.provider.images], 'tick': rows[offset]['tick'],
                                 'seed': seed, 'original_grade': e['original_grade']})
            self.cache.append((batch, seed))
            self.commands.append(self.ds.view.report['recordings'][ident]['command'])
            print('validation_member', ident, flush=True)
        self.provider.close()
        assert self.members
        protocol = {'version': 'simulated-signed-command-all-actions-v3', 'members': self.members,
                    'normalization': self.ds.normalization(), 'depth_mode': mode}
        self.set_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        write(self.out / 'validation_set.json', {'id': self.set_id, **protocol, 'unavailable': self.pending})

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
            for batch, seed in self.cache:
                torch.manual_seed(seed)
                torch.mps.manual_seed(seed)
                losses, _, _ = supervised_batch_losses(policy, batch, config, device, mode, False, 1., *coeffs, micro_batch_size=2)
                values = {k: float(x) for k, x in losses.items()}
                assert all(np.isfinite(x) for x in values.values())
                components.append(values)
            torch.mps.synchronize()
        elapsed = time.monotonic() - start
        averages = {k: float(np.mean([x[k] for x in components])) for k in components[0]}
        by_command = {}
        for command in sorted(set(self.commands)):
            own = [x for x, c in zip(components, self.commands) if c == command]
            by_command[command] = {'n': len(own), **{k: float(np.mean([x[k] for x in own])) for k in averages}}
        result = {'step': step, 'samples_seen': samples_seen, 'mean_loss': averages['loss'], 'components': averages,
                  'by_command': by_command,
                  'set_id': self.set_id, 'n_trajectories': len(self.members), 'n_poses': len(self.cache),
                  'validation_wall_s': elapsed, 'train_wall_s': train_s, 'n_train_steps': steps,
                  'overhead_fraction': elapsed / (elapsed + train_s), 'materialization_wall_s': ready - start,
                  'kind': 'cold_materialization' if cold else 'warm_ram_reuse', 'rollout_behavior_measured': False}
        self.history.append(result)
        write(self.out / 'validation_history.json', self.history)
        self.begin = time.monotonic()
        self.previous = step
        return result
