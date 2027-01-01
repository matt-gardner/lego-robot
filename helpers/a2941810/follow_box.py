"""Does the policy's plan follow the box? CPU only. usage: follow_box.py pick | time | run | show
From saved attempts (rl-6-attempts/report): picture and history stay as the policy saw them, and only the box input is computed anew as if the piece lay 30 mm elsewhere."""
import json, os, sys, time
from pathlib import Path
import numpy as np
C = Path(os.environ.get('LEGO_CODE', '/Users/matt/lego-robot-corrections')); sys.path.insert(0, str(C/'src'))
from scipy.spatial.transform import Rotation
from so101.off_path import robot_of
from so101.trajectory_data import decode_actions, decode_joints, encode_joints, load_trajectory
np.seterr(all='ignore'); H = Path(__file__).parent; D = Path(os.environ['LEGO_ROOT']); R = D/'data/collection-logs/episode-tests/rl-6-attempts/report'; K = D/'outputs/grasp-rl-1/training/weights-25'
OUT = H/'follow_box'; SHIFT, SEEDS = .03, 8; norm = json.loads((K/'metadata.json').read_text())['normalization']
SHIFTS = dict(out=(1, 0), near=(-1, 0), left=(0, 1), right=(0, -1)); WAYS = ['base', *SHIFTS, 'picture', 'still', 'moving']
say = lambda *a: print(time.strftime('%T'), *a, flush=True); cache = {}

def attempt(x):
    if x['attempt'] not in cache:
        t = load_trajectory(D/'data/trajectories'/x['trajectory']); g = robot_of(t); m = np.load(R/'motion'/f"{x['attempt']}.npz"); d = np.load(R/'decisions'/f"{x['attempt']}.npz")
        cache[x['attempt']] = t, g, {k: m[k] for k in m.files if k != 'info'}, {k: d[k] for k in d.files}
    return cache[x['attempt']]

def facts(x):
    """Every decision before the piece was moved: where the hand is relative to it. ``ahead`` points from the pan axis to the piece, ``side`` to its left."""
    t, g, m, d = attempt(x); k = x['target']; times = m['time_s']; body = m['body_poses_xyz_wxyz'][:, k, :3]; moved = np.linalg.norm(body - body[0], axis=1); base = g.frames(np.zeros(6))[0][0][:2]; rows = []
    for n, at in enumerate(d['time_s']):
        i = int(abs(times - at).argmin())
        if moved[:i + 1].max() > .001: break
        hand, later = g.hand(m['joint_positions_rad'][i]), g.hand(m['joint_positions_rad'][min(i + 30, len(times) - 1)]); far = body[i, :2] - base; ahead = far / np.linalg.norm(far); side = np.array([-ahead[1], ahead[0]]); gap = body[i, :2] - hand[:2]
        rows.append(dict(attempt=x['attempt'], kind=x['kind'], success=x['success'], n=n, frame=i, time_s=float(at), gap_mm=float(np.linalg.norm(gap) * 1e3), ahead_mm=float(gap @ ahead * 1e3), side_mm=float(gap @ side * 1e3), height_mm=float((hand[2] - body[i, 2]) * 1e3),
                         next_s_mm=float(np.linalg.norm(later - hand) * 1e3), seen=float(d['entity_visibility'][n].max()), reach_mm=float(np.linalg.norm(far) * 1e3), ahead=ahead.tolist(), side=side.tolist()))
    return rows

def lines(): return [json.loads(l) for l in (R/'attempts.jsonl').read_text().splitlines()]

def pick():
    rng = np.random.default_rng(20261224); hover, late = [], []
    for x in lines():
        if x['kind'] == 'whole' and not x['success']:
            own = [r for r in facts(x) if 2.5 <= r['time_s'] <= 6 and r['seen'] > .05 and r['next_s_mm'] < 15 and r['gap_mm'] >= 20]
            if own: hover.append([own[i] for i in rng.permutation(len(own))])
        elif x['kind'] != 'whole' and x['success']:
            own = [r for r in facts(x) if r['seen'] > .05 and r['gap_mm'] >= 5][:3]
            if own: late.append([own[int(rng.integers(len(own)))]])
    chosen = [r[0] for r in hover]; chosen += [r[1] for r in hover if len(r) > 1][:max(0, 40 - len(chosen))]; chosen = chosen[:40]; late = [r[0] for r in late]; late = [late[i] for i in rng.permutation(len(late))[:20]]
    for r in chosen: r['group'] = 'hover'
    for r in late: r['group'] = 'late'
    rows = [r for pair in zip(chosen[:20], late) for r in pair] + chosen[20:]; OUT.mkdir(exist_ok=True); (OUT/'picked.json').write_text(json.dumps(rows, indent=1))
    for name, some in (('hover', chosen), ('late', late)):
        print(name, len(some), 'decisions from', len({r['attempt'] for r in some}), 'attempts; median', {k: round(float(np.median([r[k] for r in some])), 1) for k in ('time_s', 'gap_mm', 'ahead_mm', 'side_mm', 'height_mm', 'next_s_mm', 'reach_mm')})

def boxes(x, r, shifts):
    """The box input as saved, and for the piece moved by ``shifts`` metres along ``ahead`` and ``side``."""
    from so101.control_model.live_amodal import sight
    from so101.live_dense_photo import PROFILES
    from so101.wrist_renderer import PartLibrary
    t, g, m, d = attempt(x)
    if 'library' not in cache:
        import mitsuba as mi; mi.set_variant('scalar_rgb')  # The parts' outlines need no GPU.
        cache['library'] = PartLibrary()
        with np.load(PROFILES/'dense_arm_visual_v1.npz', allow_pickle=False) as rig: cache['camera'] = json.loads(rig['meta'].item())['camera']
    hull, camera = cache['library'].hull(t.parts[x['target']]), cache['camera']; body = m['body_poses_xyz_wxyz'][r['frame'], x['target']]; link = m['arm_poses_xyz_wxyz'][r['frame'], camera['link']]
    turn, rot = (Rotation.from_quat(np.roll(q, -1)).as_matrix() for q in (body[3:], link[3:])); origin, basis = link[:3] + rot @ np.array(camera['pos']), rot @ np.array(camera['rot']); middle = (hull.min(0) + hull.max(0)) / 2; found = []
    for a, s in shifts:
        move = np.array([*(a * np.array(r['ahead']) + s * np.array(r['side'])), 0.]); found.append(sight(hull @ turn.T + body[:3] + move, turn @ middle + body[:3] + move, origin, basis))
    return np.array(found, np.float32)

def sample(d, n):
    k = d['entity_mask'].shape[1]
    return dict(images=d['images'][n], history_state=d['history_state'][n], history_action=d['history_action'][n], actions=np.zeros((50, 6), np.float32), entity_box=d['entity_box'][n], entity_visibility=d['entity_visibility'][n], entity_mask=d['entity_mask'][n],
                entity_depth_m=np.zeros(k, np.float32), entity_depth_valid=np.zeros(k, np.float32), entity_camera_position=np.zeros((k, 3), np.float32), task='grasp', roles=[str(v) for v in d['roles'][n]])

def variants(x, r, others):
    t, g, m, d = attempt(x); base = sample(d, r['n']); found = dict(base=base); new = boxes(x, r, [(0, 0), *[(SHIFT * a, SHIFT * s) for a, s in SHIFTS.values()]])
    assert np.abs(new[0] - base['entity_box'][0]).max() < 1e-6, ('my box is not the saved one', new[0], base['entity_box'][0])
    for name, box in zip(SHIFTS, new[1:]):
        changed = base['entity_box'].copy(); changed[0] = box; found[name] = dict(base, entity_box=changed)
    other = others[r['attempt'], r['n']]; found['picture'] = dict(base, images=attempt(other[0])[3]['images'][other[1]])
    found['still'] = dict(base, history_state=np.repeat(base['history_state'][-1:], 4, 0), history_action=np.repeat(base['history_action'][-1:], 4, 0))
    # As if the hand had come from 60 mm/s behind, towards the piece, ending where it is now.
    q = m['joint_positions_rad'][r['frame']].astype(float); J = np.stack([(g.hand(q + e) - g.hand(q - e)) / 2e-4 for e in np.eye(6)[:4] * 1e-4], 1); way = np.array([*(r['ahead_mm'] * np.array(r['ahead']) + r['side_mm'] * np.array(r['side'])), 0.]); way *= .06 / 30 / max(np.linalg.norm(way), 1e-9)
    step = np.zeros(6); step[:4] = np.degrees(np.linalg.pinv(J, rcond=.05) @ way); back = -np.arange(3, -1, -1)[:, None] * step
    found['moving'] = dict(base, history_state=(base['history_state'][-1:] + back / np.array(norm['state_std'])).astype(np.float32), history_action=(base['history_action'][-1:] + back / np.array(norm['action_std'])).astype(np.float32))
    return found

def model():
    import torch
    torch.set_num_threads(14); torch.backends.mps.is_available = lambda: False
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import BatchPolicy
    loaded = load_entity_checkpoint(K, 'cpu'); loaded[0].float().eval(); return BatchPolicy(loaded, 'cpu', sizes=(8,))

def plans(policy, samples, seeds):
    """[samples, seeds, 50, 6]: the usual sampling, but each input is read once and its memory shared by all seeds."""
    import torch
    from lerobot.policies.common.flow_matching import euler_integrate
    from lerobot.policies.common.vla_utils import make_att_2d_masks
    m, c = policy.policy.model, policy.policy.config; shape = (c.chunk_size, c.max_action_dim); began = time.time()
    with torch.no_grad():
        images = {id(s['images']): None for s in samples}; o = policy.observation(samples); prefix, pad, att, _ = m._prefix_with_entities(*o)
        cache = m.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, att), position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None, inputs_embeds=[prefix, None], use_cache=c.use_cache)[1]; read = time.time() - began; n = len(seeds)
        for layer in cache.layers: layer.keys, layer.values = layer.keys.repeat_interleave(n, 0), layer.values.repeat_interleave(n, 0)
        noise = torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(int(s))) for s in seeds]).repeat(len(samples), 1, 1)
        wide = pad.repeat_interleave(n, 0); out = euler_integrate(lambda x, at: m._denoise_step_entity(prefix_pad_masks=wide, past_key_values=cache, x_t=x, timestep=at), noise, c.num_steps)
    global split; split = round(read, 1), round(time.time() - began - read, 1); return out[..., :6].float().numpy().reshape(len(samples), n, 50, 6)

def others_for(rows, by):
    """Another decision's picture for each: from another attempt of the same group."""
    rng = np.random.default_rng(5); found = {}
    for r in rows:
        pool = [q for q in rows if q['group'] == r['group'] and q['attempt'] != r['attempt']]; q = pool[int(rng.integers(len(pool)))]; found[r['attempt'], r['n']] = by[q['attempt']], q['n']
    return found

def run(limit=None):
    rows = json.loads((OUT/'picked.json').read_text()); by = {x['attempt']: x for x in lines()}; others = others_for(rows, by); policy = model(); say('model loaded'); began = time.time()
    part = int(sys.argv[2]) if len(sys.argv) > 2 else None  # 0 or 1: every other decision.
    for i, r in enumerate(rows[:limit]):
        if part is not None and i % 2 != part: continue
        path = OUT/f"{r['attempt']}-{r['n']}.npz"
        if path.exists(): continue
        v = variants(by[r['attempt']], r, others); seeds = [1000 * i + e for e in range(SEEDS)]
        if limit: # The saved plan, with the seed the policy had then.
            d = attempt(by[r['attempt']])[3]; t = attempt(by[r['attempt']])[0]; one = plans(policy, [v['base'], v['out']], [int(d['seed'][r['n']]), 7])[0, 0]
            plan = decode_joints(decode_actions(one, encode_joints(d['applied_before_rad'][r['n']], t.joint_limits).astype(np.float32), norm), t.joint_limits); say('against the plan saved on the GPU: largest difference', np.degrees(abs(plan - d['plan_rad'][r['n']])).max().round(4), 'degrees', split)
        found = dict(zip(v, plans(policy, list(v.values()), seeds))); say('reading, denoising', split)
        if not limit: np.savez(path, **found)
        import psutil; say(i + 1, 'of', len(rows), r['group'], round((time.time() - began) / 60, 1), 'min;', round(psutil.Process().memory_info().rss / 1e9, 1), 'GB, available', round(psutil.virtual_memory().available / 1e9))

if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'pick': pick()
    elif what == 'time': run(1)
    elif what == 'run': run()
