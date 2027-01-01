"""How fast does the new layer come to count? A few thrown-away steps on the CPU from the real saved state, for several input scales. Nothing is written. usage: lie_steps.py STEPS SCALE...
Only grasp corrections on training piles, so the new layer gets more reason to move than in the real mix. The learning rate is the run's own."""
import copy, json, os, pickle, sys, time
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-sft-next/src', '/Users/matt/lego-robot-sft-next/scripts']
import numpy as np
import torch
from torch.utils.data import default_collate
from so101.control_model import modeling_entity_smolvla as m
from so101.off_path import robot_of
from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses
from so101.trajectory_data import decode_actions, decode_joints, load_trajectory
from stage_rolling_continuation import add_model_parts
W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT']); KEPT = ROOT / 'outputs/entity-sft-corrections-1/training/kept/012363'; torch.set_num_threads(8)
norm = json.loads((KEPT / 'metadata.json').read_text())['normalization']; near = pickle.loads((W / 'near/rendered.pkl').read_bytes()); steps, scales = int(sys.argv[1]), [float(x) for x in sys.argv[2:]]
t = load_trajectory(ROOT / 'data/trajectories' / json.loads((W / 'score/windows.json').read_text())[0]['trajectory']); robot, l = robot_of(t), np.asarray(t.joint_limits); J = lambda q: np.clip(decode_joints(np.asarray(q, float), l), l[:, 0], l[:, 1])
def lie(q): R = robot.frames(J(q))[4][1]; return np.arctan2(R[1, 0], R[0, 0])
T, E = near['train']['samples'], [near['eval']['samples'][i] for i in np.linspace(0, 97, 16).astype(int)]
def batch(S): b = default_collate([dict(s) for s in S]); b['images'] = b['images'].float().div_(255); return b
def plans(policy, config, on):
    policy.model.use_lie = on; b = batch(E)
    with isolated_evaluation(policy, 'cpu'), torch.no_grad(): c = supervised_batch_losses(policy, b, config, 'cpu', 'blind', False, 1., 1., 1., .1, micro_batch_size=16, window_seeds=[961000] * len(E), sample_actions=True)
    policy.model.use_lie = True; return decode_actions(c.numpy(), b['history_action'].numpy()[:, -1] * norm['action_std'] + norm['action_mean'], norm)
def shares(policy, config):
    """The new part and the part of the direction, both against the length of the piece token before its norm."""
    M = policy.model; b = torch.stack([s['entity_box'][list(s['roles']).index('object')] for s in E]).float(); rest = torch.zeros(len(b), M.entity_numeric_proj[0].in_features - 9); rest[:, 0] = 1.
    with torch.no_grad():
        full = M.entity_numeric_proj(torch.cat([b, rest], 1)); flat = b.clone(); flat[:, [0, 1, 5]] = b[:, [0, 1, 5]].mean(0); place = full - M.entity_numeric_proj(torch.cat([flat, rest], 1)); new = M.entity_lie(config.lie_scale * m.lie_between_jaws(b)); size = seen['roles'].float()
        length = (size + full).norm(dim=1).mean()
    return float(new.norm(dim=1).mean() / length), float(place.norm(dim=1).mean() / length)
start, seen, inner = torch.load(KEPT / 'training_state.pt', map_location='cpu', weights_only=False), {}, m.role_embeddings
m.role_embeddings = lambda *a: seen.__setitem__('all', inner(*a)) or seen['all']
for scale in scales:
    state = dict(start, model=dict(start['model']), optimizer=copy.deepcopy(start['optimizer']), log=dict(start['log'], model_parts=dict(start['log']['model_parts']))); add_model_parts(state, lie_input=scale)
    config = m.EntityModelConfig(history_steps=4, depth_input=False, current_rgb_only=True, box_sights=True, **state['log']['model_parts']); policy = m.load_smolvla(next((ROOT / 'hf/hub/models--lerobot--smolvla_base/snapshots').iterdir())); m.attach_entity_modules(policy, config); policy.to('cpu').train(); policy.float(); policy.model.box_to_base = .78; own = dict(policy.named_parameters())
    with torch.no_grad():
        for n, v in state['model'].items(): own[n].copy_(v)
    P = [p for p in policy.parameters() if p.requires_grad]; o = torch.optim.AdamW(P, lr=1e-4, weight_decay=1e-10); o.load_state_dict(state['optimizer']); o.param_groups[0]['lr'] = state['log']['steps'][-1]['learning_rate']
    first = plans(policy, config, True); seen['roles'] = torch.stack([seen['all'][i, list(s['roles']).index('object')] for i, s in enumerate(E)]); rng, losses = np.random.default_rng(0), []; torch.manual_seed(0)
    print(f'{time.strftime("%T")} scale {scale:g}, rate {o.param_groups[0]["lr"]:.2e}; new part, place part of the token:', '%.4f %.3f' % shares(policy, config), flush=True)
    for step in range(1, steps + 1):
        b = batch([T[i] for i in rng.integers(len(T), size=12)]); loss = supervised_batch_losses(policy, b, config, 'cpu', 'blind', False, 1., 1., 1., .1)[0]; o.zero_grad(); loss['loss'].backward(); size = torch.nn.utils.clip_grad_norm_(P, 10.); o.step(); losses.append(float(loss['action_loss']))
        if step % 10 == 0 or step == steps:
            on, off = plans(policy, config, True), plans(policy, config, False); mm = lambda a, b: np.median([np.linalg.norm(robot.hand(J(x[49])) - robot.hand(J(y[49]))) * 1e3 for x, y in zip(a, b)]); deg = lambda a, b: np.degrees([abs((lie(x[49]) - lie(y[49]) + np.pi / 2) % np.pi - np.pi / 2) for x, y in zip(a, b)])
            print(f'{time.strftime("%T")}   step {step}: parts %.4f %.3f' % shares(policy, config), f'| largest weight {policy.model.entity_lie.weight.abs().max():.1e} | action loss, last 5: {np.mean(losses[-5:]):.3f} | gradient {float(size):.1f} | the new part alone moves the plan {mm(on, off):.1f} mm, turns it {np.median(deg(on, off)):.1f} deg (most {deg(on, off).max():.0f}); all steps moved it {mm(on, first):.1f} mm', flush=True)
    del policy, o, P, own, state
