"""DOES THE MODEL FORESEE THAT A PIECE WILL MOVE (Matt by 262ce8a1, Jan 1)? Its depth and direction answers for the next 50 rows, given the actions that were really carried out, against what really happened. No training.
Plays of loop-1 after step 720. Each decision with 50 rows left, by what the told piece did in those rows:
  stays       never more than 3 mm from where it was, not held at the start
  pushed      more than 20 mm from where it was, and never held in the window: knocked, pushed, slid or fell
  taken       not held at the start, held later in the window, and then more than 20 mm away
  carried     held at the start and through the window, more than 20 mm
  lost        held at the start, not at the end, and then over 2 cm from its place in the hand (10:35Z, before anything was asked: without this a hand that holds still counted as 'lost')
HELD = over 10 frames the piece moves over 6 mm and with the hand: its place in the hand's frame changes under 4 mm.
The predicted direction and depth of row k, with the camera's true pose of row k, give a place in the world. Predicted MOVEMENT = that place at row k minus that place at row 1 (so a wrong distance at the start does not count as movement).
  foreseen share  = sum(predicted movement . true movement) / sum(|true movement|^2): 1 perfect, 0 = says "it stays"
  error           = |predicted - true movement|, against |true movement| (the reference "it stays")
Asked: (1) executed actions, noise level .02; (2) its own plan, rows up to 15 only, where plan and deed are the same; (3) executed actions of ANOTHER decision of the same group (if the answer does not change, the actions do not matter).
Only rows where the piece is truly 3 cm or more in front of the camera and the predicted ray points forward (dir z > .3).
FIXED BEFORE MEASURING, at row 49, 95% ranges over plays:  foresees pushes: share >= .5 | partly: range above 0 and share >= .15 | does not: else
usage: foresee.py prepare | ask WEIGHTS | show WEIGHTS | lessons"""
import json
from pathlib import Path
import pickle
import sys

import numpy as np

import byheart as b

W, FILE = Path(__file__).parent, Path(__file__).with_name('foresee.pkl')
ROWS, HZ = 50, 30


def frames_of(links, rig):
    """Origins and axes (columns right, down, forward) of the wrist camera, [N, 3] and [N, 3, 3]."""
    from scipy.spatial.transform import Rotation
    turn = Rotation.from_quat(np.roll(links[:, 3:], -1, axis=1)).as_matrix()
    return links[:, :3] + turn @ np.asarray(rig['pos'], float), turn @ (np.asarray(rig['rot'], float) * [1., -1., -1.])


class Once:
    """A saved play whose arrays are read once; what is taken from it is copied, so the whole arrays can go (Jan 1 10:25Z: 11,616 views kept over 100 GB of pictures alive and paused a test)."""

    def __init__(self, file):
        self.file, self.read = np.load(file, allow_pickle=True), {}

    def __getitem__(self, key):
        if key not in self.read:
            self.read[key] = self.file[key]
        return self.read[key]


def held_of(piece, origin, axes):
    """Per frame: does the piece move with the hand over the next 10 frames?"""
    inside, n = np.einsum('nij,ni->nj', axes, piece - origin), len(piece)
    held = np.zeros(n, bool)
    for f in range(n - 10):
        if np.linalg.norm(piece[f + 10] - piece[f]) > .006 and np.abs(inside[f:f + 11] - inside[f]).max() < .004 and np.linalg.norm(inside[f] - [0, .018, .071]) < .05:
            held[f:f + 11] = True
    return held


def kind_of(piece, held, f, inside):
    """The group of the window after frame f, and the largest way the piece went in it."""
    way = np.linalg.norm(piece[f + 1:f + ROWS + 1] - piece[f], axis=1)
    own = held[f:f + ROWS + 1]
    last = float(way[-1])
    if own[0]:
        return ('carried' if own[-1] and last > .02 else 'lost' if not own[-6:].any() and np.linalg.norm(inside[f + ROWS] - inside[f]) > .02 else None), last
    if own.any():
        return ('taken' if last > .02 else None), last
    return ('stays' if way.max() < .003 else 'pushed' if last > .02 else None), last


def prepare():
    from so101.control_model.seen_scene import wrist_rig
    from so101.trajectory_data import encode_actions, encode_joints, load_trajectory
    norm = json.loads((b.ROOT / 'outputs/loop-1-fork-390/weights-880-mean/metadata.json').read_text())['normalization']
    loop, data, rig, found, skipped = b.P / 'loop/plays', b.P / 'other-commands/rl-starts-1/data/trajectories', wrist_rig(), [], 0
    for line in map(json.loads, (loop / 'attempts.jsonl').read_text().splitlines()):
        if (line.get('step') or 0) <= 720 or line['command'] not in ('place', 'grasp'):
            continue
        m, d = (Once(loop / k / f"{line['attempt']}.npz") for k in ('motion', 'decisions'))
        t, piece, links = m['time_s'], m['body_poses_xyz_wxyz'][:, line['target'], :3], m['arm_poses_xyz_wxyz'][:, rig['link']]
        origin, axes = frames_of(links, rig)
        held, applied = held_of(piece, origin, axes), m['applied_joint_targets_rad']
        inside = np.einsum('nij,ni->nj', axes, piece - origin)
        folder = next((x for x in (data / line['trajectory'], b.P / 'loop/answered/trajectories' / line['trajectory']) if (x / 'trajectory.json').exists()), None)
        if folder is None:
            skipped += 1
            continue
        limits = np.asarray(load_trajectory(folder).joint_limits)
        for k, at in enumerate(d['time_s']):
            f = int(np.argmin(abs(t - at)))
            if f + ROWS >= len(t) or abs(t[f + ROWS] - t[f] - ROWS / HZ) > .05:
                continue
            kind, way = kind_of(piece, held, f, inside)
            if kind is None:
                continue
            sample = {key: np.array(d[key][k]) for key in ('history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')}
            last = (sample['history_action'][-1] * np.asarray(norm['action_std']) + np.asarray(norm['action_mean'])).astype(np.float32)
            ticks = np.clip(np.round((t[f + 1:f + ROWS + 1]) / .002).astype(int) - 1, 0, len(applied) - 1)  # What was told at the end of each row.
            sample.update(task=line['command'], roles=d['roles'][k].tolist(), entity_depth_m=np.zeros(4, np.float32), entity_depth_valid=np.zeros(4, np.float32), entity_camera_position=np.zeros((4, 3), np.float32),
                          actions=encode_actions(encode_joints(applied[ticks], limits).astype(np.float32), last, norm).astype(np.float32))
            first = d['roles'][k].tolist().index('object')
            found.append(dict(decision=k, attempt=line['attempt'], success=bool(line['success']), command=line['command'], group=kind, way=way, first=first, seen=bool(d['entity_box'][k][first, 7] > .5), sample=sample,
                              planned=encode_actions(encode_joints(d['plan_rad'][k], limits).astype(np.float32), last, norm).astype(np.float32),
                              piece=piece[f:f + ROWS + 1].copy(), origin=origin[f:f + ROWS + 1].copy(), axes=axes[f:f + ROWS + 1].copy()))
    from collections import Counter
    print('ALL', len(found), Counter(r['group'] for r in found), 'plays', len({r['attempt'] for r in found}), 'without a folder', skipped)
    rng, chosen = np.random.default_rng(0), []
    for g in ('stays', 'pushed', 'taken', 'carried', 'lost'):
        own = [r for r in found if r['group'] == g]
        chosen += [own[i] for i in sorted(rng.permutation(len(own))[:400])]
    for name in sorted({r['attempt'] for r in chosen}):  # Only now the pictures, of the chosen ones.
        images = np.load(loop / 'decisions' / f'{name}.npz')['images']
        for r in chosen:
            if r['attempt'] == name:
                r['sample']['images'] = images[r['decision']].copy()
    FILE.write_bytes(pickle.dumps(chosen))
    gap = [float(np.abs(r['planned'][:12] - r['sample']['actions'][:12]).mean()) for r in chosen]
    print('READY', Counter(r['group'] for r in chosen), Counter((r['group'], r['success']) for r in chosen), 'plan against deed, first 12 rows, in spreads: median', round(float(np.median(gap)), 3))


def ask(weights):
    import torch
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import NEEDED, BatchPolicy
    from torch.nn.functional import pad
    torch.mps.set_per_process_memory_fraction(5e9 / torch.mps.recommended_max_memory())
    rows, loaded, out = pickle.loads(FILE.read_bytes()), load_entity_checkpoint(b.ROOT / 'outputs' / weights, 'mps'), []
    loaded[0].float().eval()
    policy, model, config = BatchPolicy(loaded, 'mps', sizes=(4,)), loaded[0].model, loaded[0].config
    shape, rng, other = (config.chunk_size, config.max_action_dim), np.random.default_rng(1), {}
    for g in {r['group'] for r in rows}:
        own = [i for i, r in enumerate(rows) if r['group'] == g]
        turned = np.roll(rng.permutation(own), 1)
        other.update(zip(np.roll(turned, -1).tolist(), turned.tolist()))
    for low in range(0, len(rows), 4):
        own = rows[low:low + 4]
        with torch.no_grad():
            seen = policy.observation([{k: r['sample'][k] for k in NEEDED if k in r['sample']} for r in own])
            answers = {}
            for name, actions in (('deed', [r['sample']['actions'] for r in own]), ('plan', [r['planned'] for r in own]), ('another', [rows[other[low + i]]['sample']['actions'] for i in range(len(own))])):
                a, made = torch.from_numpy(np.stack(actions)).float().to('mps'), []
                a = pad(a, (0, shape[1] - a.shape[-1]))
                for k in range(2):
                    noise = torch.randn((1, *shape), generator=torch.Generator().manual_seed(k)).expand(len(own), *shape).to('mps')
                    _, box, depth, *_ = model.forward_entity(*seen[:5], a, *seen[5:], noise=noise, time=torch.full((len(own),), .02, device='mps'))
                    made.append((box[..., :3].float().cpu().numpy(), depth.float().exp().cpu().numpy()))
                answers[name] = np.mean([m[0] for m in made], 0), np.mean([m[1] for m in made], 0)
        for i, r in enumerate(own):
            out.append({name: (box[i, :, r['first']], depth[i, :, r['first']]) for name, (box, depth) in answers.items()})
        if low % 200 == 0:
            torch.mps.empty_cache()
            print(low, flush=True)
    (W / f"foresee-{weights.replace('/', '-')}.pkl").write_bytes(pickle.dumps(out))
    print('ASKED', weights, len(out))


def moves(r, answer):
    """True and predicted movement since row 1, [50, 3] in mm, and which rows count."""
    ray, depth = answer
    o, x, true = r['origin'][1:], r['axes'][1:], r['piece'][1:]
    inside = ray / np.linalg.norm(ray, axis=1, keepdims=True)
    good = (inside[:, 2] > .3) & (np.einsum('nij,ni->nj', x, true - o)[:, 2] > .03)
    place = o + np.einsum('nij,nj->ni', x, inside * (depth / np.maximum(inside[:, 2], .3))[:, None])
    return 1e3 * (true - true[0]), 1e3 * (place - place[0]), good & good[0]


def show(weights):
    rows, answers, rng = pickle.loads(FILE.read_bytes()), pickle.loads((W / f"foresee-{weights.replace('/', '-')}.pkl").read_bytes()), np.random.default_rng(0)

    def line(title, own, name, k):
        """Foreseen share, errors and ranges over plays at row k."""
        made = [(rows[i]['attempt'], *(v[k] for v in moves(rows[i], answers[i][name]))) for i in own]
        made = [(a, t, p) for a, t, p, good in made if good]
        if len(made) < 8:
            return print(f'   {title}: {len(made)} only')
        t, p, who = np.array([m[1] for m in made]), np.array([m[2] for m in made]), np.array([m[0] for m in made])
        each = [np.flatnonzero(who == x) for x in sorted(set(who))]
        share = lambda j: float((t[j] * p[j]).sum() / max(1e-9, (t[j] ** 2).sum()))
        many = [share(np.concatenate([each[i] for i in rng.integers(len(each), size=len(each))])) for _ in range(1000)]
        true, error = np.linalg.norm(t, axis=1), np.linalg.norm(p - t, axis=1)
        print(f"   {title}: {len(made)} decisions in {len(each)} plays | moved {np.median(true):.0f} mm, says it moves {np.median(np.linalg.norm(p, axis=1)):.0f} | foreseen share {share(np.arange(len(t))):+.2f} (95% {np.percentile(many, 2.5):+.2f} to {np.percentile(many, 97.5):+.2f}) | error {np.median(error):.0f} mm, 'it stays' {np.median(true):.0f} | nearer than 'it stays' in {np.mean(error < true):.0%}")
    for g in ('stays', 'pushed', 'taken', 'carried', 'lost'):
        own = [i for i, r in enumerate(rows) if r['group'] == g]
        print(g.upper())
        line('deed, row 49', own, 'deed', 49), line('actions of another, row 49', own, 'another', 49)
        line('deed, row 15', own, 'deed', 14), line('own plan, row 15', own, 'plan', 14)
        if g in ('pushed', 'taken', 'lost'):
            for ok in (True, False):
                line(f"deed, row 49, {'successes' if ok else 'failures'}", [i for i in own if rows[i]['success'] == ok], 'deed', 49)
            line('deed, row 49, piece in the picture now', [i for i in own if rows[i]['seen']], 'deed', 49)
            far = [i for i in own if np.linalg.norm(rows[i]['piece'][-1] - rows[i]['piece'][0]) > .05]
            line('deed, row 49, moved over 5 cm', far, 'deed', 49)


def lessons():
    """How many taught windows show a told piece that moves without being held? Every frame with 50 rows after it counts once."""
    from collections import Counter
    from so101.control_model.seen_scene import wrist_rig
    from so101.trajectory_data import load_trajectory
    rig, rng = wrist_rig(), np.random.default_rng(0)
    lines = [json.loads(x) for f in ('answered', 'answered-held') for x in (b.P / f'loop/{f}.jsonl').read_text().splitlines()]
    for source, command in (('play', 'grasp'), ('play', 'place'), ('mass', 'grasp'), ('play', 'push')):
        own = [x for x in lines if x.get('source') == source and x['command'] == command]
        count, used, any_pushed = Counter(), 0, 0
        for i in rng.permutation(len(own))[:250]:
            folder = b.P / 'loop/answered/trajectories' / own[i]['trajectory']
            if not (folder / 'trajectory.json').exists():
                continue
            t = load_trajectory(folder)
            bodies, links = np.asarray(t['body_poses_xyz_wxyz'], float), np.asarray(t['arm_poses_xyz_wxyz'], float)
            if len(bodies) <= ROWS + 11:
                continue
            piece = bodies[:, t.command['target_index'], :3]
            origin, axes = frames_of(links.reshape(len(links), -1, 7)[:, rig['link']], rig)
            held = held_of(piece, origin, axes)
            inside = np.einsum('nij,ni->nj', axes, piece - origin)
            kinds = [kind_of(piece, held, f, inside)[0] or 'between' for f in range(len(piece) - ROWS)]
            count.update(kinds)
            used, any_pushed = used + 1, any_pushed + ('pushed' in kinds)
        total = max(1, sum(count.values()))
        print(f'{source} {command}: {len(own)} lessons, {used} read;', {k: f'{v / total:.1%}' for k, v in count.most_common()}, f'| lessons with any pushed window {any_pushed / max(1, used):.0%}', flush=True)


if __name__ == '__main__':
    dict(prepare=prepare, ask=ask, show=show, lessons=lessons)[sys.argv[1]](*sys.argv[2:])
