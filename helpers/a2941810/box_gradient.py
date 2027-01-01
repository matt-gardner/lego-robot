"""Where does the gradient of the auxiliary box loss go? CPU only, weights before RL (k), float32. Examples: successful attempts, real pictures, the motion that followed as target, future boxes computed with the sight code. Nothing is saved or changed."""
import json, sys, time, numpy as np, torch, follow_box as f
from so101.train_entity_sim import supervised_batch_losses, supervised_loss_terms
from torch.utils.data import default_collate
f.K = f.D/'outputs/original-entity-sft-256-k/training'; policy = f.model(); m, c = policy.policy.model, policy.config; m.rl_train_full_model = False; rng = np.random.default_rng(3); norm = f.norm
for p in policy.policy.parameters(): p.requires_grad_(True)
def example(x, n):
    t, g, mo, d = f.attempt(x); s = f.sample(d, n); i = int(abs(mo['time_s'] - d['time_s'][n]).argmin()); E = c.max_entities; frames = np.arange(i + 1, i + 51)
    if frames[-1] >= len(mo['time_s']) - 1: return None
    q = f.encode_joints(mo['requested_joint_targets_rad'][np.rint(mo['time_s'][i:i + 50] / .002).astype(int)], t.joint_limits); last = f.encode_joints(d['applied_before_rad'][n], t.joint_limits)
    from so101.trajectory_data import encode_actions
    box = np.zeros((50, E, 9), np.float32); box[:, 0] = [f.boxes(x, dict(frame=int(k), ahead=[1, 0], side=[0, 1]), [(0, 0)])[0] for k in frames]; one = np.zeros((50, E), np.float32); one[:, 0] = 1
    s.update(actions=encode_actions(q, last, norm).astype(np.float32), action_is_pad=np.zeros(50, bool), future_box=box, future_visibility=one, future_center_valid=one, future_shape_valid=one, future_depth_m=0 * one, future_depth_valid=0 * one, entity_box_valid=np.array([True] + [False] * (E - 1))); return s
good = [x for x in f.lines() if x['success']]; samples = []
for i in rng.permutation(len(good)):
    n = int(rng.integers(0, max(1, good[i]['decisions'] - 5))); s = example(good[i], n)
    if s is not None: samples.append(s)
    if len(samples) == 56: break
more, samples = samples[16:], samples[:16]
GROUPS = [('vision', 'vision'), ('entity embedding', 'entity_n'), ('history', 'history'), ('state', 'state_proj'), ('action expert', 'lm_expert'), ('action in/out', 'action_'), ('tracking head', 'tracking_head'), ('tracking head', 'entity_to_expert'), ('language transformer', 'vlm.')]
def norms():
    total = {}
    for name, p in policy.policy.named_parameters():
        if p.grad is not None: k = next((g for g, key in GROUPS if key in name), 'other: ' + name.split('.')[1]); total[k] = total.get(k, 0) + float(p.grad.square().sum())
    return {k: v ** .5 for k, v in total.items()}
from dataclasses import replace
def variant(role_only, share): m.entity_config = replace(m.entity_config, role_only_tracking=role_only); m.box_to_base = share
def pairs(some):
    for a in range(0, len(some), 2):
        batch = default_collate([dict(s, images=torch.from_numpy(s['images'])) for s in some[a:a + 2]]); batch['images'] = batch['images'].float() / 255; yield batch
def grads(role_only, share, loss, level=None):
    """Mean gradient over the examples, two at a time. ``level`` fixes the noise: 1 is pure noise, 0 the true actions."""
    variant(role_only, share); policy.policy.zero_grad(set_to_none=True); value = 0; torch.manual_seed(0); draw = type(m).sample_time
    m.sample_time = (lambda n, dev: torch.full((n,), float(level))) if level is not None else (lambda n, dev: draw(m, n, dev))
    for batch in pairs(samples):
        out = supervised_batch_losses(policy.policy, batch, c, 'cpu', 'blind', False, 1., 1., 1., .1, micro_batch_size=2)[0]; (out[loss] * 2 / len(samples)).backward(); value += float(out[loss]) * 2 / len(samples)
    return value, norms()
def shared(): return torch.cat([p.grad.flatten() for n, p in policy.policy.named_parameters() if p.grad is not None and 'tracking_head' not in n and 'entity_to_expert' not in n])
HEAD = [p for n, p in policy.policy.named_parameters() if 'tracking_head' in n or 'entity_to_expert' in n]
def fit(some, steps=400, lr=1e-4):
    """Let only the predictor learn to do without the box, on fixed features, so that its gradient is that of a predictor that has settled."""
    variant(True, 0.); kept, own = [], type(m)._tracking_predictions
    m._tracking_predictions = lambda s, e, *, detach_features=False: (kept.append((s.detach(), e.detach())), own(m, s, e, detach_features=True))[1]
    batches = []
    with torch.no_grad():
        for r in range(4):
            for batch in pairs(some): supervised_batch_losses(policy.policy, batch, c, 'cpu', 'blind', False, 1., 1., 1., .1, micro_batch_size=2); batches.append(batch)
    del m._tracking_predictions; opt = torch.optim.AdamW(HEAD, lr=lr, weight_decay=0); order = np.random.default_rng(0); track = []
    for step in range(steps):
        opt.zero_grad(); total = 0
        for k in order.integers(len(batches), size=8):
            batch = batches[k]; o = own(m, *kept[k], detach_features=True); zero = torch.zeros(2, 50, m.config.max_action_dim); total = total + supervised_loss_terms((zero, *o, zero), batch, batch['entity_mask'].bool(), 'cpu', 1., 1., .1)['box_loss'] / 8
        total.backward(); opt.step(); track.append(float(total))
    print('predictor alone, box loss:', [round(float(np.mean(track[a:a + 20])), 3) for a in range(0, steps, 60)], flush=True)
if __name__ == '__main__':
    import psutil; began = time.time(); show = lambda title, v, n: print(f'{title:44} loss {v:.4f} |', ', '.join(f'{k} {x:.2e}' for k, x in sorted(n.items())), flush=True)
    with torch.no_grad():
        kept = {}; hooks = [module.register_forward_hook(lambda mod, i, o, name=name: kept.setdefault(name, []).append(o.float().norm(dim=-1).flatten())) for name, module in (('position', m.state_proj), ('history', m.history_motion_proj), ('picture', m.vlm_with_expert.get_vlm_model().connector), ('entity', m.entity_norm))]
        variant(False, 0.); [supervised_batch_losses(policy.policy, b, c, 'cpu', 'blind', False, 1., 1., 1., .1, micro_batch_size=2) for b in pairs(samples)]; [h.remove() for h in hooks]
        print('length of embeddings, median:', {k: round(float(torch.cat(v).median()), 2) for k, v in kept.items()}, 'time embedding', m.history_time_embedding.weight.norm(dim=1).tolist(), 'state formula', float((m.state_proj.bias.square().sum() + m.state_proj.weight[:, :6].square().sum()).sqrt()), flush=True)
    va, na = grads(False, 0., 'action_loss'); show('action loss', va, na); A = shared(); print('GB', round(psutil.Process().memory_info().rss / 1e9, 1), round(time.time() - began), 's', flush=True)
    vb, nb = grads(False, 0., 'box_loss'); show('box loss, as now', vb, nb); print('   parts outside the predictor with any gradient from it:', [k for k, v in nb.items() if k != 'tracking head' and v > 0], flush=True)
    def compare(title, role_only):
        v, n = grads(role_only, 1., 'box_loss'); show(title, v, n); B = torch.zeros_like(A); g = shared()
        if len(g) != len(A): print('   other parameters touched', len(g), len(A)); return
        print(f'   shared weights: size against the action loss {float(g.norm() / A.norm()):.3f}, cosine with it {float(A @ g / A.norm() / g.norm()):.3f}; by part', {k: round(n[k] / na[k], 3) for k in na if k in n}, flush=True)
    compare('box loss, through, predictor sees the box', False); compare('box loss, through, role only, before fitting', True)
    fit(more); compare('box loss, through, role only, fitted', True)
    for level in (.1, .5, .95):
        for loss in ('action_loss', 'box_loss'): show(f'{loss}, role only, noise {level}', *grads(True, 1., loss, level))
    print(round(time.time() - began), 's')
