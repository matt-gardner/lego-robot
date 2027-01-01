"""Does the policy turn the hand by what it sees? Probes only, nothing is trained. usage: turn.py OUT NAME=WEIGHTS...   (work/turn; stops at rollouts_off or near_stop)

Grasp states of evaluation piles; the same noise; variants: as it is / the picture of another state / a grey picture / the box turned by 90 degrees about the line of sight.
Features of the same states and of training piles, for a regression.
"""
import json
import os
from pathlib import Path
import pickle
import sys
import time
CODE = Path('/Users/matt/lego-robot-play')
sys.path[:0] = [str(CODE / 'src')]
H, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
say = lambda *a: print(time.strftime('%T'), *a, flush=True)


def leave():
    if (H / 'rollouts_off').exists() or (H / 'near_stop').exists():
        raise SystemExit('asked to stop: gives everything back')


def build(out, config, normalization):
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import EVALUATION, CorrectionBatches
    make = lambda where: EntityTrajectoryDataset(where, 50, config.history_steps, config.max_entities, normalization=normalization, wrist_rgb_provider=object(), current_rgb_only=True, box_sights=config.box_sights)
    near = pickle.loads((H / 'near/rendered.pkl').read_bytes())
    kept = {'eval': dict(samples=list(near['eval']['samples']), keys=[('eval', r['recording']) for r in near['eval']['rows']]), 'train': dict(samples=list(near['train']['samples']), keys=[('train', r['recording']) for r in near['train']['rows']])}
    for (s, _), i, c in ((x, i, w['command']) for i, (x, w) in enumerate(zip(pickle.loads((H / 'score/rendered.pkl').read_bytes())['cache'], json.loads((H / 'score/windows.json').read_text())))):
        if c == 'grasp':
            s['images'] = (s['images'] * 255).round().byte(); kept['eval']['samples'].append(s); kept['eval']['keys'].append(('ordinary', i))
    for name, part, use, most in (('turneval', 'eval', EVALUATION, 10 ** 6), ('turntrain', 'train', None, 900)):
        batches = CorrectionBatches(H / f'near-{name}/sft', make, seed=0, workers=1, renderer={'samples': 256}, use=use)
        try:
            entries, keys = batches.snapshot.view.report['corrections'], []
            for key, (_, _, segment, _, _) in sorted(batches.snapshot.data.items()):
                rid, frame = batches.snapshot.segments[segment][0]['recording_id'], int(key.rsplit(':', 1)[1])
                if frame == entries[rid]['decision_frame']:
                    keys.append((key, rid))
            import numpy as np
            keys = [keys[i] for i in sorted(np.random.default_rng(0).permutation(len(keys))[:most])]
            for low in range(0, len(keys), 100):
                leave()
                kept[part]['samples'] += [p['sample'] for p in batches.packets([k for k, _ in keys[low:low + 100]])]; kept[part]['keys'] += [(name, r) for _, r in keys[low:low + 100]]
                say(name, min(low + 100, len(keys)), 'of', len(keys), 'rendered')
        finally:
            batches.close()
    (out / 'rendered.tmp').write_bytes(pickle.dumps(kept)); (out / 'rendered.tmp').rename(out / 'rendered.pkl')
    return kept


def main():
    import numpy as np
    import torch
    from torch.utils.data import default_collate
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses
    from so101.trajectory_data import decode_actions
    out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
    torch.mps.set_per_process_memory_fraction(10 * 2 ** 30 / torch.mps.recommended_max_memory())
    kept = pickle.loads((out / 'rendered.pkl').read_bytes()) if (out / 'rendered.pkl').exists() else None

    def turned(box):
        """The same piece at the same place, its outline turned by a quarter about the line of sight."""
        b = box.numpy().astype(float); d = b[[0, 1, 5]] / np.linalg.norm(b[[0, 1, 5]]); total = 2 * b[2]; two = total - b[6]
        S = np.array([[two / 2 + b[3], b[4], b[7]], [b[4], two / 2 - b[3], b[8]], [b[7], b[8], b[6]]])
        K = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]]); R = np.outer(d, d) + K; S = R @ S @ R.T
        return torch.tensor([b[0], b[1], b[2], (S[0, 0] - S[1, 1]) / 2, S[0, 1], b[5], S[2, 2], S[0, 2], S[1, 2]], dtype=box.dtype)

    for name, where in (part.split('=') for part in sys.argv[2:]):
        if (out / f'{name}.npz').exists():
            continue
        leave()
        policy, config, st = load_entity_checkpoint(ROOT / 'outputs' / where, 'mps'); policy.float().eval()
        kept = kept or build(out, config, st)
        seen, model, found = {}, policy.model, {}
        hook = model.action_out_proj.register_forward_pre_hook(lambda _, a: seen.__setitem__('action', a[0].detach())); inner = model.vlm_with_expert.forward; whole = model._prefix_with_entities

        def forward(*args, **kwargs):
            result = inner(*args, **kwargs); inputs = kwargs.get('inputs_embeds')
            if inputs is not None and inputs[1] is None:
                seen['prefix'] = result[0][0].detach()
            return result

        def prefix(images, *args, **kwargs):
            seen['count'] = model.vlm_with_expert.embed_image(images[0][:1]).shape[1]
            return whole(images, *args, **kwargs)
        model.vlm_with_expert.forward, model._prefix_with_entities = forward, prefix
        rng = np.random.default_rng(1)
        try:
            with isolated_evaluation(policy, 'mps'), torch.no_grad():
                for part in ('eval', 'train'):
                    S = kept[part]['samples']; other = np.roll(rng.permutation(len(S)), 1); order = np.argsort(other); swap = [int(x) for x in np.roll(order, len(S) // 2)]
                    for kind, draw in ((('own', 0), ('own', 1), ('swap', 0), ('grey', 0), ('box', 0)) if part == 'eval' and name != 'k' else (('own', 0), ('swap', 0)) if part == 'eval' else (('own', 0),)):
                        rows = []
                        for low in range(0, len(S), 16):
                            leave(); some = []
                            for i in range(low, min(low + 16, len(S))):
                                s = dict(S[i])
                                if kind == 'swap': s['images'] = S[swap[i]]['images']
                                if kind == 'grey': s['images'] = torch.full_like(s['images'], 128)
                                if kind == 'box':
                                    slot = [r == 'object' for r in s['roles']].index(True); s['entity_box'] = s['entity_box'].clone(); s['entity_box'][slot] = turned(s['entity_box'][slot])
                                some.append(s)
                            batch = default_collate(some); batch['images'] = batch['images'].float().div_(255)
                            chosen = supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=16, window_seeds=[961000 + draw] * len(some), sample_actions=True)
                            last = batch['history_action'].numpy()[:, -1] * st['action_std'] + st['action_mean']
                            rows.append(decode_actions(chosen.float().cpu().numpy(), last, st))
                            if kind == 'own' and draw == 0:
                                slot = torch.tensor([[r == 'object' for r in s['roles']].index(True) for s in some]); p, n = seen['prefix'].float().cpu(), config.max_entities
                                for key, v in (('object', p[torch.arange(len(some)), p.shape[1] - n + slot].numpy()), ('image', p[:, :seen['count']].numpy().astype(np.float16)), ('action', seen['action'][:, :15].float().mean(1).cpu().numpy()), ('late', seen['action'][:, 35:].float().mean(1).cpu().numpy())):
                                    found.setdefault(f'{part}_{key}', []).append(v)
                                if part == 'eval': found.setdefault('eval_wanted', []).append(decode_actions(batch['actions'].numpy()[..., :6], last, st))
                        found[f'{part}_plan_{kind}{draw}'] = np.concatenate(rows)
                        say(name, part, kind, draw, 'done;', seen['count'], 'image tokens')
        finally:
            hook.remove(); del model.vlm_with_expert.forward, model._prefix_with_entities
        np.savez(out / f'{name}.tmp.npz', **{k: np.concatenate(v) if isinstance(v, list) else v for k, v in found.items()}); (out / f'{name}.tmp.npz').rename(out / f'{name}.npz')
        del policy, model, inner, whole, found; torch.mps.empty_cache()
    say('TURN DONE')


if __name__ == '__main__':
    main()
