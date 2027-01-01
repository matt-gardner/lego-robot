"""The depth answer on the windows the model is taught with most, beside the distance sets: is it short at 90-120 mm everywhere, or only there? Windows of the older corrections (open table, as the learning check), drawn evenly over recordings; the model's answer at row 1 with its own plan.
usage: depth_diet.py prepare SET COUNT | ask WEIGHTS SET"""
import json
from pathlib import Path
import pickle
import sys

import numpy as np

import byheart as b

W = Path(__file__).parent


def prepare(name, count):
    import rl_sft
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches
    norm = json.loads((b.ROOT / 'outputs/c-1/weights-492-mean/metadata.json').read_text())['normalization']
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer=rl_sft.RENDERER)
    provider.seen = Errors()

    def make(root, excluded=()):
        found = EntityTrajectoryDataset(root, 50, 4, 4, normalization=norm, excluded_sources=excluded, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
        found.target_mask, found.blind_grasps, found.untaught_moments, found.open_table = True, {}, {}, 1.
        return found
    made = CorrectionBatches(rl_sft.DATA / f'corrections/{name}/sft', make, seed=0, workers=1, renderer=rl_sft.RENDERER, restart_bytes=int(3.8e9))
    rng, of, report = np.random.default_rng(0), {}, made.snapshot.view.report
    for key, (_, _, segment, _, _) in made.snapshot.data.items():
        of.setdefault(made.snapshot.segments[segment][0]['recording_id'], []).append(key)
    chosen = [rid for rid in sorted(of) if report['recordings'][rid]['command'] in ('grasp', 'place')]
    chosen = [chosen[i] for i in rng.permutation(len(chosen))[:int(count)]]
    keys, out = [of[rid][rng.integers(len(of[rid]))] for rid in chosen], []
    for low in range(0, len(keys), 16):
        for rid, key, p in zip(chosen[low:low + 16], keys[low:low + 16], made.packets(keys[low:low + 16])):
            out.append(dict(rid=rid, key=key, command=report['recordings'][rid]['command'], kind=report['corrections'][rid].get('newest', 'older'), sample={k: (v.numpy() if hasattr(v, 'numpy') else v) for k, v in p['sample'].items()}))
        print(len(out), 'of', len(keys), flush=True)
    (W / f'depth-diet-{name}.pkl').write_bytes(pickle.dumps(out))
    made.close()


def ask(weights, name):
    import torch
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import NEEDED, BatchPolicy
    torch.mps.set_per_process_memory_fraction(5e9 / torch.mps.recommended_max_memory())
    loaded = load_entity_checkpoint(b.ROOT / 'outputs' / weights, 'mps')
    loaded[0].float().eval()
    policy, model, config, found = BatchPolicy(loaded, sizes=(4,)), loaded[0].model, loaded[0].config, []
    rows = [r for r in pickle.loads((W / f'depth-diet-{name}.pkl').read_bytes()) if np.asarray(r['sample']['future_depth_valid'])[0, list(r['sample']['roles']).index('object')] > .5]
    for low in range(0, len(rows), 4):
        own = rows[low:low + 4]
        with torch.no_grad():
            seen = policy.observation([{k: r['sample'][k] for k in NEEDED if k in r['sample']} for r in own])
            noise = torch.randn((1, config.chunk_size, config.max_action_dim), generator=torch.Generator().manual_seed(0)).expand(len(own), -1, -1).to('mps')
            depth = model.sample_actions_entity(*seen, noise=noise)[2].float().exp().cpu().numpy()
        for i, r in enumerate(own):
            j, true = list(r['sample']['roles']).index('object'), np.asarray(r['sample']['future_depth_m'])
            found.append((1e3 * true[0, j], 1e3 * depth[i, 0, j], r['command'], float(np.asarray(r['sample']['future_visibility'])[0, j])))
    true, said = np.array([f[0] for f in found]), np.array([f[1] for f in found])
    for low, high in ((40, 60), (60, 75), (75, 90), (90, 105), (105, 120), (120, 160), (160, 220), (220, 400)):
        k = (true >= low) & (true < high)
        if k.sum() > 4:
            ratio = said[k] / true[k]
            print(weights, name, f'true {low}-{high} mm: {k.sum()} windows, answer/true median {np.median(ratio):.3f} ({np.percentile(ratio, 25):.3f} to {np.percentile(ratio, 75):.3f})')


if __name__ == '__main__':
    dict(prepare=prepare, ask=ask)[sys.argv[1]](*sys.argv[2:])
