"""How far do plans of one state lie apart by their noise, and what does the action part look at? Probe only, nothing is trained.
usage: noise_draws.py OUT NAME=WEIGHTS...     Uses states rendered before; stops at rollouts_off or near_stop. LIMIT=n for a trial, DEVICE=cpu."""
import json, os, pickle, sys, time
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-play/src']
import numpy as np
import torch
from torch.utils.data import default_collate
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses
from so101.trajectory_data import decode_actions
H, ROOT, DEVICE, LIMIT = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), os.environ.get('DEVICE', 'mps'), int(os.environ.get('LIMIT', 10 ** 6))
say = lambda *a: print(time.strftime('%T'), *a, flush=True)
GROUPS = ('image', 'words', 'joints', 'past', 'piece', 'others', 'plan')


def leave():
    if (H / 'rollouts_off').exists() or (H / 'near_stop').exists(): raise SystemExit('asked to stop: gives everything back')


def states():
    """near 98 grasps first, then grasps further off, those with two comparable ways before others; then the close goals."""
    turn = pickle.loads((H / 'turn/rendered.pkl').read_bytes())['eval']; ways = {(r['view'], r['key']): r for r in json.loads((H / 'ways-eval.json').read_text())}
    far = lambda a, b: np.degrees(abs((a - b + np.pi / 2) % np.pi - np.pi / 2)); first, two, rest = [], [], []
    for i, key in enumerate(turn['keys']):
        r = ways.get(tuple(key)); w = r and r['ways']
        if key[0] == 'eval': first.append(i); continue
        if not w: continue
        best = min(w, key=lambda x: far(x, r['way'])); o = [far(x, r['way']) for x in w if far(x, best) > 35]
        (two if r['left'] >= 10 and o and min(o) - far(best, r['way']) < 15 else rest).append(i)
    pick = np.random.default_rng(0); grasp = first + two[:160] + [rest[j] for j in sorted(pick.permutation(len(rest))[:max(0, 250 - min(len(two), 160))])]
    out = [('grasp', i, turn['samples'][i]) for i in grasp]
    for s in ('close', 'closemore'): out += [(s, i, x) for i, x in enumerate(pickle.loads((H / s / 'rendered.pkl').read_bytes())[s]['samples'])]
    say(len(first), 'near grasps,', len(two), 'grasps with two comparable ways,', len(out), 'states in all'); return out


class Watch:
    """Where the action part looks, first half second of the plan: share of the attention, and how much each group's contribution varies from state to state."""
    def __init__(self, model):
        self.m, self.on, self.call, self.sums, self.tokens = model, False, 0, {}, {}; e = model.vlm_with_expert; self.inner, self.whole = e.eager_attention_forward, model._prefix_with_entities
        e.eager_attention_forward, model._prefix_with_entities = self.attend, self.prefix

    def close(self): del self.m.vlm_with_expert.eager_attention_forward, self.m._prefix_with_entities

    def prefix(self, images, image_masks, words, *a, **k):
        out = self.whole(images, image_masks, words, *a, **k); p = out[0]
        if self.on:
            n, w = self.m.entity_config.max_entities, words.shape[1]; h = self.m.entity_config.history_steps; image = p.shape[1] - n - h - 1 - w
            assert image > 0; self.where = np.concatenate([np.full(image, 0), np.full(w, 1), [2], np.full(h, 3), np.full(n, 5)]); self.call = 0
            g = p.float().cpu()
            for b in range(len(g)):
                lab = self.where.copy(); lab[p.shape[1] - n + self.slot[b]] = 4
                for j in range(6):
                    use = torch.from_numpy((lab == j) & out[1][b].cpu().numpy()); v = g[b, use]
                    if len(v): self.tokens.setdefault(GROUPS[j], []).append((len(v), v.norm(dim=1).mean().item(), v.mean(0).numpy()))
            self.mask = out[1]
        return out

    def attend(self, mask, batch, dim, q, k, v):
        if self.on and q.shape[1] == 50:
            layer, step = self.call % self.layers, self.call // self.layers; self.call += 1
            if step in (0, 9):
                Q, K, V = q[:, :15].float().transpose(1, 2), k.float().transpose(1, 2), v.float().transpose(1, 2); r = Q.shape[1] // K.shape[1]
                K, V = K.repeat_interleave(r, 1), V.repeat_interleave(r, 1)
                P = torch.where(mask[:, None, :15], Q @ K.transpose(2, 3) * dim ** -.5, torch.finfo(torch.float32).min).softmax(-1); P = P.mean(2)  # Mean over the first 15 plan steps: batch, head, key.
                n = P.shape[-1]; lab = np.tile(np.r_[self.where, np.full(n - len(self.where), 6)], (batch, 1)); lab[np.arange(batch), len(self.where) - self.m.entity_config.max_entities + self.slot] = 4; lab = torch.from_numpy(lab).to(P.device)
                share, parts = [], []
                for j in range(7):
                    w = P * (lab == j)[:, None]; share.append(w.sum(-1).mean(1)); parts.append((w[..., None] * V).sum(2).flatten(1))
                share, parts = torch.stack(share, 1).cpu().numpy(), torch.stack(parts, 1).cpu().numpy().astype(np.float64)
                s = self.sums.setdefault((step, layer), [0, 0., 0., 0., 0.]); total = parts.sum(1)
                s[0] += batch; s[1] = s[1] + share.sum(0); s[2] = s[2] + parts.sum(0); s[3] = s[3] + (parts ** 2).sum(0); s[4] = s[4] + np.linalg.norm(parts, axis=2).sum(0)
        return self.inner(mask, batch, dim, q, k, v)


def main():
    out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
    if DEVICE == 'mps': torch.mps.set_per_process_memory_fraction(10 * 2 ** 30 / torch.mps.recommended_max_memory())
    S = [x for x in states() if x[0] != 'grasp']; goal = np.array([s['roles'].index('destination') for _, _, s in S])
    if LIMIT < len(S): S = [S[i] for i in np.linspace(0, len(S) - 1, LIMIT).astype(int)]
    (out / 'states.json').write_text(json.dumps([(a, int(i)) for a, i, _ in S])); rng = np.random.default_rng(3)
    kind = np.array([a == 'grasp' for a, _, _ in S]); swap = np.arange(len(S))
    for g in (True, False):
        own = np.flatnonzero(kind == g); p = rng.permutation(own); swap[p] = np.roll(p, 1)
    slot = np.array([[r == 'object' for r in s['roles']].index(True) for _, _, s in S])
    some = np.r_[np.flatnonzero(kind)[:98], np.flatnonzero(~kind)[:232]]
    jobs = [('one', 0, 1., 10, None), ('one', 1, 1., 10, None), ('swap-goal', 0, 1., 10, None)]
    for name, where in (p.split('=') for p in sys.argv[2:]):
        if (out / f'{name}.npz').exists(): continue
        leave(); policy, config, st = load_entity_checkpoint(ROOT / 'outputs' / where, DEVICE); policy.float().eval(); model = policy.model; found = {}
        draw_noise, steps = model.sample_noise, model.config.num_steps; assert steps == 10
        watch = Watch(model); watch.layers = model.vlm_with_expert.num_vlm_layers
        try:
            inner, tokens = model.vlm_with_expert.forward, dict(goal=[], piece=[])

            def forward(*a, **k):
                r = inner(*a, **k); g = k.get('inputs_embeds')
                if g is not None and g[1] is None and watch.on:
                    p = r[0][0].detach().float().cpu().numpy(); n = p.shape[1] - config.max_entities
                    tokens['goal'].append(p[np.arange(len(p)), n + goal[I]]); tokens['piece'].append(p[np.arange(len(p)), n + slot[I]])
                return r
            model.vlm_with_expert.forward = forward
            with isolated_evaluation(policy, DEVICE), torch.no_grad():
                for title, d, scale, n, only in jobs:
                    rows = []; model.sample_noise = lambda shape, device, scale=scale: scale * draw_noise(shape, device); model.config.num_steps = n; watch.on = title == 'one' and d == 0
                    own = np.arange(len(S)) if only is None else only[only < len(S)]
                    for low in range(0, len(own), 16):
                        leave(); I = own[low:low + 16]; batch = []
                        for i in I:
                            s = dict(S[i][2]); o = S[swap[i]][2]
                            if title == 'swap-image': s['images'] = o['images']
                            if title == 'swap-piece': s['entity_box'] = s['entity_box'].clone(); s['entity_box'][slot[i]] = o['entity_box'][slot[swap[i]]]
                            if title == 'swap-goal': s['entity_box'] = s['entity_box'].clone(); s['entity_box'][goal[i]] = o['entity_box'][goal[swap[i]]]
                            if title == 'swap-arm': s['history_state'], s['history_action'] = o['history_state'], o['history_action']
                            batch.append(s)
                        batch = default_collate(batch); batch['images'] = batch['images'].float().div_(255); watch.slot = slot[I]
                        chosen = supervised_batch_losses(policy, batch, config, DEVICE, 'blind', False, 1., 1., 1., .1, micro_batch_size=16, window_seeds=[970000 + 1000 * d + int(i) for i in I], sample_actions=True)
                        last = np.stack([S[i][2]['history_action'].numpy()[-1] for i in I]) * st['action_std'] + st['action_mean']; rows.append(decode_actions(chosen.float().cpu().numpy(), last, st))
                        if title == 'one' and d == 0: found.setdefault('wanted', []).append(decode_actions(batch['actions'].numpy()[..., :6], last, st))
                    found[f'{title}:{d}'] = np.concatenate(rows); say(name, title, d, 'done')
        finally:
            del model.vlm_with_expert.forward; (out / f'{name}-tokens.pkl').write_bytes(pickle.dumps({k: np.concatenate(v) for k, v in tokens.items()})) if tokens['goal'] else None
            watch.close(); del model.sample_noise; model.config.num_steps = steps
        found['wanted'] = np.concatenate(found['wanted']); found['some'] = some
        (out / f'{name}-look.pkl').write_bytes(pickle.dumps(dict(sums=watch.sums, tokens=watch.tokens, groups=GROUPS)))
        np.savez(out / f'{name}.tmp.npz', **found); (out / f'{name}.tmp.npz').rename(out / f'{name}.npz')
        del policy, model, watch, found, draw_noise
        if DEVICE == 'mps': torch.mps.empty_cache()
    say('DRAWS DONE')


if __name__ == '__main__':
    main()
