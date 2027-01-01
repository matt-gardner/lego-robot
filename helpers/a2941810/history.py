"""Pure probes on the 98 near states; nothing is trained. usage: history.py OUT NAME=WEIGHTS...

1. The same picture, box and newest frame; only the three older frames and orders differ: as they were / a copy of the newest (stood still) /
   hidden from attention / as if the hand came moving toward the planner's target / as if moving away from it.
2. Loss and gradient of the action loss by plan step (first 15 of 50), on ordinary windows and on near states with standing and moving hands.
"""
import json
import os
from pathlib import Path
import pickle
import sys
import time

CODE = Path('/Users/matt/lego-robot-play')
sys.path[:0] = [str(CODE / 'src')]
H, ROOT, DRAWS = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), 4
say = lambda *a: print(time.strftime('%T'), *a, flush=True)


def leave():
    if (H / 'rollouts_off').exists() or (H / 'near_stop').exists():
        raise SystemExit('asked to stop: gives everything back')


def main():
    import numpy as np
    import torch
    from torch.utils.data import default_collate
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses
    from so101.trajectory_data import decode_actions

    out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
    torch.mps.set_per_process_memory_fraction(10 * 2 ** 30 / torch.mps.recommended_max_memory())
    near = pickle.loads((H / 'near/rendered.pkl').read_bytes())['eval']['samples']
    ordinary = [s for s, _ in pickle.loads((H / 'score/rendered.pkl').read_bytes())['cache']]
    ordinary = [ordinary[i] for i in np.random.default_rng(0).permutation(len(ordinary))[:96]]
    for s in ordinary:
        s['images'] = (s['images'] * 255).round().to(torch.uint8) if s['images'].is_floating_point() else s['images']
    for name, where in (part.split('=') for part in sys.argv[2:]):
        if (out / f'{name}.npz').exists():
            continue
        leave()
        policy, config, st = load_entity_checkpoint(ROOT / 'outputs' / where, 'mps')
        policy.float().eval(); model, found = policy.model, {}
        S, M, A, B = (np.asarray(st[k], np.float32) for k in ('state_std', 'state_mean', 'action_std', 'action_mean'))

        def with_past(sample, kind):
            s = dict(sample); state, order = s['history_state'].numpy() * S + M, s['history_action'].numpy() * A + B
            if kind == 'still':
                state, order = np.repeat(state[-1:], 4, 0), np.repeat(order[-1:], 4, 0)
            elif kind in ('toward', 'away'):
                plan = decode_actions(s['actions'].numpy()[None, :, :6], order[-1][None], st)[0]
                step = (plan[14] - plan[0]) / 14; step[5] = 0; step *= min(1., .8 / max(np.abs(step[:5]).max(), 1e-6))  # Degrees per frame, at most what the arm does on its way.
                step = step if kind == 'toward' else -step
                back = np.arange(3, -1, -1)[:, None]
                state, order = state[-1] - back * step, order[-1] - back * step
            s['history_state'], s['history_action'] = torch.from_numpy(((state - M) / S).astype(np.float32)), torch.from_numpy(((order - B) / A).astype(np.float32))
            return s

        whole = model._prefix_with_entities

        def hidden(*args, **kwargs):
            prefix, pad, attention, entities = whole(*args, **kwargs)
            end = prefix.shape[1] - entities.shape[1]; pad = pad.clone(); pad[:, end - config.history_steps:end - 1] = False
            return prefix, pad, attention, entities
        with isolated_evaluation(policy, 'mps'), torch.no_grad():
            for kind in ('as it was', 'still', 'hidden', 'toward', 'away'):
                if kind == 'hidden':
                    model._prefix_with_entities = hidden
                samples, plans = [with_past(s, kind) for s in near], []
                for draw in range(DRAWS):
                    rows = []
                    for low in range(0, len(samples), 16):
                        leave()
                        some = samples[low:low + 16]; batch = default_collate(some); batch['images'] = batch['images'].float().div_(255)
                        chosen = supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=16, window_seeds=[961000 + draw] * len(some), sample_actions=True)
                        rows.append(decode_actions(chosen.float().cpu().numpy(), batch['history_action'].numpy()[:, -1] * A + B, st))
                    plans.append(np.concatenate(rows))
                found[f'plans {kind}'] = np.stack(plans)
                if kind == 'hidden':
                    del model._prefix_with_entities
                say(name, kind, 'done')
        # Loss and gradient by step. Only the action part's own weights: the share between steps is what counts.
        still = [np.abs((s['history_state'].numpy()[-1] - s['history_state'].numpy()[0]) * S)[:5].max() < .3 for s in near]
        groups = {'ordinary': ordinary, 'near, standing': [s for s, q in zip(near, still) if q], 'near, moving': [s for s, q in zip(near, still) if not q]}
        for p in policy.parameters():
            p.requires_grad = False
        own = [p for part in (model.vlm_with_expert.lm_expert, model.action_in_proj, model.action_time_mlp_in, model.action_time_mlp_out, model.action_out_proj) for p in part.parameters()]
        np.savez_compressed(out / f'{name}-plans.npz', **found); torch.mps.empty_cache()
        for p in own:
            p.requires_grad = True
        seen, inner = {}, model.forward_entity

        def forward(*args, **kwargs):
            seen['out'] = inner(*args, **kwargs)
            return seen['out']
        model.forward_entity = forward
        for title, samples in groups.items():
            loss, norms, total = np.zeros(50), [], [None, None]
            count = 0
            for draw in range(2):
                for low in range(0, len(samples), 8):
                    leave()
                    some = samples[low:low + 8]
                    batch = default_collate(some); batch['images'] = batch['images'].float().div_(255)
                    supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=16, window_seeds=[7000 + 997 * draw + low + i for i in range(len(some))])
                    each = seen.pop('out')[0][:, :, :6]
                    loss += each.detach().float().sum(0).mean(1).cpu().numpy(); count += len(some)
                    parts = []
                    for k, part in enumerate((each[:, :15], each[:, 15:])):
                        grads = torch.autograd.grad(part.sum() / (len(some) * 300), own, retain_graph=k == 0, allow_unused=True)
                        flat = torch.cat([(g if g is not None else torch.zeros_like(p)).float().flatten().cpu() for g, p in zip(grads, own)])
                        parts.append(flat); total[k] = flat * len(some) if total[k] is None else total[k] + flat * len(some)
                    a, b = parts; norms.append([a.norm().item(), b.norm().item(), (a @ b / (a.norm() * b.norm())).item()])
                    del each, parts, a, b, flat, grads
                    torch.mps.empty_cache()
            a, b = (x / count for x in total)
            found[f'loss {title}'], found[f'gradient {title}'] = loss / count, np.array([a.norm().item(), b.norm().item(), (a @ b / (a.norm() * b.norm())).item()])
            say(name, title, count, '| share of the loss in the first 15 steps', round(float(loss[:15].sum() / loss.sum()), 3), '| gradient of all windows together: first', *(round(float(x), 4) for x in found[f'gradient {title}'][:2]), 'rest, same direction', round(float(found[f'gradient {title}'][2]), 2), '| of single batches', np.mean(norms, 0).round(4).tolist())
            del total, a, b
        del model.forward_entity
        np.savez_compressed(out / f'{name}.npz', **found)
        del policy, model, inner, whole, own
        torch.mps.empty_cache()
    say('HISTORY DONE')


if __name__ == '__main__':
    main()
