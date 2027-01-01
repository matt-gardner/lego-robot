"""Does the model read from the picture how the piece lies (coordinator, Dec 28 06:05Z)? On pictures that exist already, so without a renderer; runs on the processor.
usage: lie_probe.py gather                                inputs -> lie-probe.pkl, with a check of the box against stored inputs
       lie_probe.py plans NAME=WEIGHTS [mps|cpu] [GROUP ...]   plans of 4 noises, saved as it goes -> lie-probe/NAME-plans.npz
       lie_probe.py features NAME=WEIGHTS [mps|cpu]       what the picture part gives and what the action part reads -> lie-probe/NAME-{after,read}.npy
       lie_probe.py report NAME ...                        probe A
       lie_probe.py read NAME ...                          probe B
Groups: T near = windows the winner trained on (close to the piece); U turned = the told piece turned in the same moment, training piles, NEVER trained on (1,800 answers); V turned = the same on validation piles; V same = other grasps on validation piles.
The told box is worked out from the pieces' shapes (nearest surface wins, the arm left out), not from the renderer's mask; `gather` says how far that is off on the winner's own stored inputs.
Fixed readings (coordinator): trained slope >= 0.5 and unseen < 0.2 = by heart; trained < 0.2 = not even learnt, then `read` decides: readable on unseen piles clearly better than without the picture = teach far more turning; else the picture part is the bottleneck."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

W, ROOT, P = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), Path(os.environ['LEGO_PLANNER'])
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
import numpy as np

OUT, FILE, SIZE, DRAWS, ROLL, JAW, CLOSED = W / 'lie-probe', W / 'lie-probe.pkl', 8, 4, 4, 5, -.1
OUT.mkdir(exist_ok=True)
say = lambda *a: print(time.strftime('%T'), *a, flush=True)
WINNER = 'clean-corrections/training/averaged'


def opened(folder):
    from so101.trajectory_data import load_trajectory
    return load_trajectory(folder, piles=ROOT / 'data/piles', robots=ROOT / 'data/robot')


def visible_box(trajectory, bodies, links):
    """The numbers of ``seen_command`` for the told piece in one frame, and how many pixels of it show."""
    from so101.arm_planner import rotation, surface_points
    from so101.control_model.seen_command import FOCAL, HEIGHT, IN_FRONT, WIDTH, box_of_pixels, camera_frame, middle_of, numbers
    from so101.control_model.seen_scene import wrist_rig
    rig, own = wrist_rig(), trajectory.command['target_index']
    origin, axes = camera_frame(links[rig['link']], rig)
    depth, piece = np.full((HEIGHT + 40, WIDTH + 40), np.inf), np.full((HEIGHT + 40, WIDTH + 40), -1)
    near = np.linalg.norm(bodies[:, :3] - origin, axis=1) < .35
    for index in np.flatnonzero(near):
        points = np.asarray(surface_points(trajectory.pile.part_bytes[index], .001), float) @ rotation(bodies[index, 3:]).T + bodies[index, :3]
        seen = (points - origin) @ axes
        seen = seen[seen[:, 2] > IN_FRONT]
        x, y = seen[:, 0] / seen[:, 2] * FOCAL + WIDTH / 2, seen[:, 1] / seen[:, 2] * FOCAL + HEIGHT / 2
        keep = (x > -15) & (x < WIDTH + 15) & (y > -15) & (y < HEIGHT + 15)
        if not keep.any():
            continue
        x, y, z = x[keep], y[keep], seen[keep, 2]
        reach = int(np.ceil(.0005 * FOCAL / z.min()))  # Points lie 1 mm apart; each covers the pixels around it.
        for dx in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                close = (abs(dx) <= .0005 * FOCAL / z + .3) & (abs(dy) <= .0005 * FOCAL / z + .3)
                a, b, c = np.floor(y[close]).astype(int) + 20 + dy, np.floor(x[close]).astype(int) + 20 + dx, z[close]
                ok = (a >= 0) & (b >= 0) & (a < depth.shape[0]) & (b < depth.shape[1])
                a, b, c = a[ok], b[ok], c[ok]
                order = np.argsort(-c)
                a, b, c = a[order], b[order], c[order]
                nearer = c < depth[a, b]
                depth[a[nearer], b[nearer]], piece[a[nearer], b[nearer]] = c[nearer], index
    mask = (piece == own)[20:-20, 20:-20]
    part = json.loads(trajectory.pile.part_bytes[own])
    cloud = np.asarray(surface_points(trajectory.pile.part_bytes[own], .002), float)
    middle = (cloud.min(0) + cloud.max(0)) / 2
    return numbers((middle_of(bodies[own], middle) - origin) @ axes, box_of_pixels(mask, 30)), int(mask.sum())


def needed(trajectory, tick):
    told, phase = np.asarray(trajectory['requested_joint_targets_rad']), np.asarray(trajectory['tick_phase'])
    close = np.flatnonzero(phase[tick:] == 'close')
    if not len(close):
        return None
    rows = np.minimum(np.round(tick + np.arange(50) / 30 / .002).astype(int), len(told) - 1)
    return float(np.degrees(told[tick + close[0], ROLL] - told[max(tick - 1, 0), ROLL])), told[rows], told[max(tick - 1, 0)]


def gather():
    load_trajectory = opened
    norm = lambda where: json.loads((ROOT / 'outputs' / where / 'metadata.json').read_text())['normalization']
    old, new = norm('entity-sft-corrections-2-same-model/training'), norm(WINNER)
    assert all(np.allclose(old[k], new[k]) for k in ('state_mean', 'state_std', 'action_mean', 'action_std') if k in old), 'other normalization'
    # The check of the box: the winner's stored inputs with the piece in view.
    off, lost = [], Counter()
    for path in sorted((P / 'other-commands/dagger-3/attempts/decisions').glob('*.npz'))[:40]:
        row = next((r for r in map(json.loads, (path.parents[1] / 'attempts.jsonl').read_text().splitlines()) if r['attempt'] == path.stem), None)
        if row is None or row['command'] != 'grasp':
            continue
        with np.load(path) as z, np.load(path.parents[1] / 'motion' / path.name) as motion:
            trajectory = load_trajectory(ROOT / 'data/trajectories' / row['trajectory'])
            keys = {k: motion[k].shape for k in motion.files}
            for d in range(0, len(z['time_s']), 5):
                i = int(np.abs(motion['time_s'] - z['time_s'][d]).argmin())
                got, pixels = visible_box(trajectory, motion['body_poses_xyz_wxyz'][i], motion['arm_poses_xyz_wxyz'][i])
                want = z['entity_box'][d][list(z['roles'][d]).index('object')]
                lost[bool(want[7]), bool(got[7])] += 1
                if want[7] and got[7]:
                    off.append(np.abs(np.array(got) - want)[:7] * [1, 1, 1, 320, 240, 320, 240])
    say('box against stored inputs: in view (true, mine)', dict(lost), '| off, median', np.median(off, 0).round(3), '90%', np.percentile(off, 90, axis=0).round(2))
    rows = []

    def add(group, scene, pile, folder, sample, tick, frame):
        t = load_trajectory(folder)
        found = needed(t, tick)
        if found is None:
            return
        box, pixels = visible_box(t, np.asarray(t['body_poses_xyz_wxyz'][frame]), np.asarray(t['arm_poses_xyz_wxyz'][frame]))
        full = np.zeros((4, 8), np.float32)
        place = list(sample['roles']).index('object')
        full[place] = box
        keep = {k: np.asarray(sample[k]) for k in ('images', 'history_state', 'history_action', 'entity_mask')}
        rows.append(dict(group=group, scene=scene, pile=pile, id=Path(folder).name, need=found[0], wanted=found[1], applied=found[2], pixels=pixels, limits=np.asarray(t.joint_limits), old=np.asarray(sample['entity_box'])[place],
                         sample=dict(keep, roles=list(sample['roles']), entity_box=full, entity_visibility=np.zeros(4, np.float32))))
    C = P / 'corrections'
    for r in pickle.loads((W / 'panels/plans-grasp-turned-piece-20261226.pkl').read_bytes()):
        folder = C / 'grasp-turned-piece-20261226/trajectories' / r['pile'] / r['id']
        c = json.loads((folder / 'trajectory.json').read_text())['correction']
        add('U turned', f"{r['pile']}/{(c.get('turned') or {}).get('id', r['state'])}", r['pile'], folder, r['sample'], c['decision_tick'], frame_of(folder, c['decision_tick']))
    say(len(rows), Counter(r['group'] for r in rows))
    for r in pickle.loads((W / 'panels/sight.pkl').read_bytes())['rows']:
        folder = C / 'EVALUATION-ONLY-grasp-same-state-remade-final-20261225/trajectories' / r['pile'] / r['id']
        if folder.exists():
            c = json.loads((folder / 'trajectory.json').read_text())['correction']
            add('V same', f"{r['pile']}/{c['decision_tick']}", r['pile'], folder, r['sample'], c['decision_tick'], frame_of(folder, c['decision_tick']))
    panel = pickle.loads((W / 'panels/validation.pkl').read_bytes())
    by = defaultdict(list)
    for folder in (C / 'EVALUATION-ONLY-grasp-turned-piece-20261225/trajectories').glob('*/*'):
        by[folder.parent.name].append(folder)
    from so101.trajectory_data import decode_actions, decode_joints
    for sample, state, pile, limits in zip(panel.samples, panel.states, panel.piles, panel.limits, strict=True):
        last = np.asarray(sample['history_action'])[-1] * np.asarray(old['action_std']) + np.asarray(old['action_mean'])
        want, best = decode_joints(decode_actions(np.asarray(sample['actions'])[..., :6], last.astype(np.float32), old), limits), None
        for folder in by[pile]:
            t = load_trajectory(folder)
            tick = t.doc['correction']['decision_tick']
            found = needed(t, tick)
            if found is not None:
                gap = float(np.abs(found[1][:40] - want[:40]).max())
                best = min(best or (9, None, None), (gap, str(folder), tick))
        if best and best[0] < .01:
            add('V turned', state, pile, best[1], sample, best[2], frame_of(best[1], best[2]))
    entries = json.loads((lambda s: s / 'revisions' / json.loads((s / 'CURRENT.json').read_text())['revision'] / 'collection.json')(ROOT / 'data/corrections/round-4-B-without-faulty/sft').read_text())['recordings']
    trained, q = {v['trajectory']: k for k, v in entries.items()}, pickle.loads((W / 'near/rendered.pkl').read_bytes())['train']
    for sample, row in zip(q['samples'], q['rows'], strict=True):
        if row['trajectory'] in trained:
            folder = ROOT / 'data/corrections/round-4-B-without-faulty/trajectories' / row['trajectory']
            t = load_trajectory(folder)
            add('T near', row['recording'], row['trajectory'].split('/')[0], folder, sample, int(t.observation_ticks[row['frame']]), row['frame'])
    FILE.write_bytes(pickle.dumps(rows))
    for g in sorted({r['group'] for r in rows}):
        own = [r for r in rows if r['group'] == g]
        say(g, len(own), 'on', len({r['pile'] for r in own}), 'piles,', len({r['scene'] for r in own}), 'scenes; in view', sum(r['sample']['entity_box'].any(0)[7] for r in own), '; needed 10 degrees or more', sum(abs(r['need']) >= 10 for r in own), '; median need', np.median(np.abs([r['need'] for r in own])).round(1))


def frame_of(folder, tick):
    t = opened(folder)
    frame = int(np.searchsorted(np.asarray(t.observation_ticks), tick))
    assert abs(int(t.observation_ticks[frame]) - tick) <= 1, (folder, tick)
    return frame


def model_of(where, device):
    import torch
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    torch.set_num_threads(int(os.environ.get('THREADS', 4)))
    loaded = load_entity_checkpoint(ROOT / 'outputs' / where, device)
    loaded[0].float().eval()
    return loaded


def observation(loaded, some, device):
    from so101.control_model.simulation_dataset import TASK_PROMPTS
    from so101.rollout_policy import BatchPolicy
    samples = [dict(r['sample'], actions=np.zeros((50, 6), np.float32), entity_depth_m=np.zeros(4, np.float32), entity_depth_valid=np.zeros(4, bool), entity_camera_position=np.zeros((4, 3), np.float32), task=r.get('task') or TASK_PROMPTS['grasp']) for r in some]
    return BatchPolicy(loaded, device=device, sizes=(SIZE,)).observation(samples)


def ways(loaded, some, seeds, device):
    """``[draws, rows, 50, 6]`` normalized: the picture is read once for all draws."""
    import torch
    policy, config = loaded[0], loaded[0].config
    shape = config.chunk_size, config.max_action_dim
    with torch.no_grad():
        velocity, found = policy.model._rl_velocity_function(observation(loaded, some, device)), []
        for draw in range(seeds.shape[1]):
            x = torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(int(s))) for s in seeds[:, draw]]).to(device)
            for step in range(config.num_steps):
                x = x + velocity(x, torch.full((len(some),), 1 - step / config.num_steps, dtype=torch.float32, device=device)) * (-1 / config.num_steps)
            found.append(x[..., :6].float().cpu().numpy())
    return np.array(found)


def chosen_rows(rows, groups):
    """The same rows for every model: whole scenes, drawn at random, need of 10 degrees or more somewhere in the scene and the piece in view."""
    most, keep = json.loads(os.environ.get('MOST', '{"T near": 300, "U turned": 320, "V turned": 220, "V same": 300}')), []
    for g in groups:
        by = defaultdict(list)
        for i, r in enumerate(rows):
            if r['group'] == g and r['sample']['entity_box'].any(0)[7]:
                by[r['scene']].append(i)
        names, own = sorted(k for k, v in by.items() if any(abs(rows[i]['need']) >= 10 for i in v) and ('turned' not in g or len(v) > 1)), []
        for n in np.random.default_rng(3).permutation(len(names)):
            if len(own) >= most[g]:
                break
            own += by[names[n]]
        keep += own
    return keep


def plans(pair, device='cpu', *groups):
    import torch
    from so101.trajectory_data import decode_actions, decode_joints, encode_joints
    name, where = pair.split('=')
    rows, file, done = pickle.loads(FILE.read_bytes()), OUT / f'{name}-plans.npz', {}
    if file.exists():
        with np.load(file) as z:
            done = dict(zip(z['index'].tolist(), z['plans']))
    todo = [i for i in chosen_rows(rows, groups or ('U turned', 'V turned', 'T near', 'V same')) if i not in done]
    todo = [todo[k] for k in np.random.default_rng(1).permutation(len(todo))]  # Stopped early it still is a fair sample.
    loaded = model_of(where, device)
    seed = lambda r, d: int(hashlib.sha256(f"{r['pile']}/{r['scene']}/{d}".encode()).hexdigest()[:7], 16)  # A scene's answers share their noise.
    some = [rows[i] for i in todo[:2]]
    seeds = np.array([[seed(r, d) for d in range(DRAWS)] for r in some])
    with torch.no_grad():
        shape = loaded[0].config.chunk_size, loaded[0].config.max_action_dim
        noise = torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(int(s))) for s in seeds[:, 0]]).to(device)
        usual = loaded[0].model.sample_actions_entity(*observation(loaded, some, device), noise=noise, return_tracking=False)[0][..., :6].float().cpu().numpy()
    say(name, len(todo), 'to do,', len(done), 'done; this way against the usual one: largest difference', float(np.abs(ways(loaded, some, seeds, device)[0] - usual).max()))
    began = time.time()
    for low in range(0, len(todo), SIZE):
        some = [rows[i] for i in todo[low:low + SIZE]]
        found = ways(loaded, some, np.array([[seed(r, d) for d in range(DRAWS)] for r in some]), device)
        for k, (i, r) in enumerate(zip(todo[low:low + SIZE], some)):
            last = encode_joints(r['applied'], r['limits']).astype(np.float32)
            done[i] = np.array([decode_joints(decode_actions(chunk, last, loaded[2]), r['limits']) for chunk in found[:, k]])
        if low // SIZE % 5 == 4 or low + SIZE >= len(todo):
            np.savez_compressed(OUT / 'part.npz', index=list(done), plans=np.array(list(done.values()), np.float32))
            (OUT / 'part.npz').replace(file)
            say(name, len(done), 'plans,', round((time.time() - began) / (low + len(some)), 2), 's each')
        if (W / 'lie_stop').exists():
            raise SystemExit('asked to stop')


def pictures(pair, device='cpu'):
    """Only what the picture part gives (it doesn't depend on what is told), in random order and saved as it goes, so it may be stopped."""
    import torch
    name, where = pair.split('=')
    rows, loaded, kept = pickle.loads(FILE.read_bytes()), model_of(where, device), []
    use = [i for i, r in enumerate(rows) if r['sample']['entity_box'].any(0)[7] and r['group'] != 'T near']
    use = [use[k] for k in np.random.default_rng(6).permutation(len(use))]
    began = time.time()
    for low in range(0, len(use), SIZE):
        with torch.no_grad():
            kept.append(loaded[0].model.vlm_with_expert.embed_image(observation(loaded, [rows[i] for i in use[low:low + SIZE]], device)[0][0]).float().cpu().numpy().astype(np.float16))
        if low // SIZE % 10 == 9 or low + SIZE >= len(use):
            np.save(OUT / f'{name}-after.npy', np.concatenate(kept)), np.save(OUT / f'{name}-index.npy', use[:low + SIZE])
            say(name, low + SIZE, 'of', len(use), round((time.time() - began) / (low + SIZE), 2), 's each')
        if (W / 'lie_stop').exists():
            raise SystemExit('asked to stop')


def features(pair, device='cpu'):
    import torch
    from lerobot.policies.common.vla_utils import make_att_2d_masks
    name, where = pair.split('=')
    rows, loaded, kept = pickle.loads(FILE.read_bytes()), model_of(where, device), dict(after=[], read=[])
    use = [i for i, r in enumerate(rows) if r['sample']['entity_box'].any(0)[7]]
    model = loaded[0].model
    hook = model.vlm_with_expert.get_vlm_model().connector.register_forward_hook(lambda m, i, o: kept['after'].append(o.detach().half().cpu().numpy()) and None)
    began = time.time()
    with torch.no_grad():
        for low in range(0, len(use), SIZE):
            prefix, pad, attention, _ = model._prefix_with_entities(*observation(loaded, [rows[i] for i in use[low:low + SIZE]], device))
            (seen, _), _ = model.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, attention), position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None, inputs_embeds=[prefix, None], use_cache=True)
            kept['read'].append((seen * pad[..., None]).half().cpu().numpy())
            if low // SIZE % 20 == 0:
                say(name, low, 'of', len(use), round((time.time() - began) / (low + SIZE), 2), 's each', [v[-1].shape for v in kept.values()])
            if (W / 'lie_stop').exists():
                raise SystemExit('asked to stop')
    hook.remove()
    np.save(OUT / f'{name}-index.npy', use)
    for key, value in kept.items():
        np.save(OUT / f'{name}-{key}.npy', np.concatenate(value)[:len(use)])


def between(a, b=0.):
    return (np.asarray(a) - b + 90) % 180 - 90


def turn_of(plan, applied):
    shut = np.flatnonzero(plan[:, JAW] < CLOSED)
    return float(np.degrees(plan[shut[0] if len(shut) else -1, ROLL] - applied[ROLL]))


def report(*names):
    rows, rng = pickle.loads(FILE.read_bytes()), np.random.default_rng(0)
    small = {r['trajectory'].split('/')[0] for r in json.loads((W / 'eval53.json').read_text())}

    def spread(value, own):  # value(indices) -> number; range over piles
        by = defaultdict(list)
        for i in own:
            by[rows[i]['pile']].append(i)
        piles = list(by.values())
        got = [value([i for k in rng.integers(len(piles), size=len(piles)) for i in piles[k]]) for _ in range(1000)]
        return f'{value(own):5.2f} ({np.percentile(got, 2.5):.2f} to {np.percentile(got, 97.5):.2f})'
    for name in names:
        with np.load(OUT / f'{name}-plans.npz') as z:
            plan = dict(zip(z['index'].tolist(), z['plans']))
        turn = {i: float(np.mean([turn_of(p, rows[i]['applied']) for p in some])) for i, some in plan.items()}
        ideal = {i: turn_of(rows[i]['wanted'], rows[i]['applied']) for i in plan}
        print(f'\n{name}')
        for g in ('T near', 'U turned', 'V turned', 'V same'):
            for part, keep in (('', lambda r: True), (' without the 106 piles', lambda r: r['pile'] not in small)):
                if part and not g.startswith('V'):
                    continue
                own = [i for i in plan if rows[i]['group'] == g and abs(rows[i]['need']) >= 10 and keep(rows[i])]
                if len(own) < 20:
                    continue
                slope = lambda what: lambda some: float(np.dot([what[i] for i in some], [rows[i]['need'] for i in some]) / np.dot([rows[i]['need'] for i in some], [rows[i]['need'] for i in some]))
                right = lambda some: float(np.mean([np.sign(turn[i]) == np.sign(rows[i]['need']) for i in some]))
                text = f'  {g + part:34} {len(own):4} on {len({rows[i]["pile"] for i in own}):3} piles | slope {spread(slope(turn), own)}, planner in the same 1.67 s {slope(ideal)(own):.2f} | right way {spread(right, own)} | planned turn {np.mean(np.abs([turn[i] for i in own])):.0f}, needed {np.mean(np.abs([rows[i]["need"] for i in own])):.0f} deg'
                by = defaultdict(list)
                for i in plan:
                    if rows[i]['group'] == g and keep(rows[i]):
                        by[rows[i]['scene']].append(i)
                pairs = [(a, b) for some in by.values() for x, a in enumerate(some) for b in some[x + 1:] if 10 <= abs(between(ideal[a], ideal[b])) <= 75]
                if len(pairs) >= 20:
                    follow = lambda some: float(np.median([between(turn[a], turn[b]) / between(ideal[a], ideal[b]) for a, b in pairs if rows[a]['pile'] in {rows[i]['pile'] for i in some}]))
                    text += f' | FOLLOWS the lie, same moment: {follow(own):.3f} over {len(pairs)} pairs'
                print(text)


def read(*names):
    """A small reader (two layers, as read_lie.py) predicts the needed turn, mod 180 degrees, on piles it never saw."""
    import torch
    from torch import nn
    torch.set_num_threads(int(os.environ.get('THREADS', 4)))
    rows = pickle.loads(FILE.read_bytes())

    class Reader(nn.Module):
        def __init__(self, tokens, width, box, size=128):
            super().__init__()
            self.take, self.place = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, size)), nn.Parameter(torch.randn(tokens, size) * .02)
            self.ask = nn.Sequential(nn.Linear(box, size), nn.GELU(), nn.Linear(size, size))
            self.layers = nn.ModuleList(nn.TransformerDecoderLayer(size, 4, 256, .2, batch_first=True, norm_first=True) for _ in range(2))
            self.out = nn.Sequential(nn.LayerNorm(size), nn.Linear(size, 2))

        def forward(self, tokens, box):
            q, memory = self.ask(box)[:, None], self.take(tokens) + self.place
            for layer in self.layers:
                q = layer(q, memory)
            return self.out(q[:, 0])
    first = names[0].rsplit('-', 1)[0]
    use = np.load(OUT / f'{first}-index.npy')
    data = [rows[i] for i in use]
    turn, piles, group = np.radians([r['need'] for r in data]), np.array([r['pile'] for r in data]), np.array([r['group'] for r in data])
    told = np.array([np.r_[r['sample']['entity_box'].sum(0)[:7], r['sample']['history_state'][-1]] for r in data])
    lie = np.array([np.r_[r['old'], r['sample']['history_state'][-1]] for r in data])
    held = np.array([int(hashlib.sha256(p.encode()).hexdigest(), 16) % 5 == 0 for p in piles])
    fit, tests = np.flatnonzero((group == 'U turned') & ~held), {'unseen training piles': np.flatnonzero((group == 'U turned') & held), 'validation, turned': np.flatnonzero(group == 'V turned'), 'validation, other grasps': np.flatnonzero(group == 'V same')}
    want = torch.tensor(np.c_[np.cos(2 * turn), np.sin(2 * turn)]).float()
    say('learns from', len(fit), 'pictures on', len(set(piles[fit])), 'piles')
    jobs = [('told numbers only', None, told), ('with the lie told (ceiling)', None, lie), *((n, np.load(OUT / f'{n}.npy'), told) for n in names)]
    for name, tokens, numbers in jobs:
        numbers = torch.tensor((numbers - numbers[fit].mean(0)) / np.maximum(numbers[fit].std(0), 1e-4)).float()
        x = torch.tensor(np.zeros((len(data), 1, 8), np.float32) if tokens is None else tokens.reshape(len(tokens), -1, tokens.shape[-1]).astype(np.float32))
        found = defaultdict(list)
        for seed in range(2):
            torch.manual_seed(seed)
            net, steps, pick = Reader(x.shape[1], x.shape[2], numbers.shape[1]), int(os.environ.get('STEPS', 1200)), np.random.default_rng(seed)
            opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
            plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps)
            for _ in range(steps):
                i = pick.choice(fit, 64)
                loss = (net(x[i], numbers[i]) - want[i]).square().sum(1).mean()
                opt.zero_grad(), loss.backward(), opt.step(), plan.step()
            net.eval()
            with torch.no_grad():
                for test, own in dict(tests, learned=fit[:400]).items():
                    if len(own):
                        out = np.concatenate([net(x[own[k:k + 64]], numbers[own[k:k + 64]]).numpy() for k in range(0, len(own), 64)])
                        found[test].append(np.degrees(np.arctan2(out[:, 1], out[:, 0])) / 2)
        text = []
        for test, guesses in found.items():
            own = fit[:400] if test == 'learned' else tests[test]
            need = np.degrees(turn[own])
            error = np.abs(between(np.array(guesses), need))
            big = np.abs(between(need)) >= 10
            slope = np.mean([np.dot(between(g)[big], between(need)[big]) / np.dot(between(need)[big], between(need)[big]) for g in guesses])
            text.append(f'{test} ({len(own)}): median {np.median(error):.0f} deg, within 15 {100 * (error < 15).mean():.0f}%, slope {slope:.2f}')
        say(f'{name:28}', ' | '.join(text))


if __name__ == '__main__':
    dict(gather=gather, plans=plans, pictures=pictures, features=features, report=report, read=read)[sys.argv[1]](*sys.argv[2:])
