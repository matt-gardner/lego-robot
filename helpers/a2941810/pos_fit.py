"""Is the place of piece and goal readable from the inputs and lost in the model? CPU. usage: pos_fit.py
Grasps: fitted on training piles, tested on evaluation piles. Close goals: evaluation piles only, each pile judged by a fit on the others. Nothing of this trains the model."""
import json, os, pickle, sys
from collections import defaultdict
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-sft-next/src']
import numpy as np
from so101.control_model.live_amodal import SIGHT_SCALE
from so101.control_model.modeling_entity_smolvla import CAMERA_ON_GRIPPER
from so101.off_path import robot_geometry, robot_of
from so101.trajectory_data import decode_joints, load_trajectory
W, ROOT, rng = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), np.random.default_rng(0)
norm = json.loads((ROOT / 'outputs/entity-sft-corrections-1/training/kept/012363/metadata.json').read_text())['normalization']
with np.load('/Users/matt/lego-robot-sft-next/src/so101/renderer_profiles/dense_arm_visual_v1.npz', allow_pickle=False) as f: CAMERA = np.array(json.loads(f['meta'].item())['camera']['pos'])
TURN = np.array(CAMERA_ON_GRIPPER); LOW = .008  # Taken as height of a piece's middle; the true one is not told.


def geometry(s, robot, l):
    """Metres in the jaws' frame, from the box numbers and the joints alone."""
    q = np.clip(decode_joints(s['history_state'].numpy()[-1] * np.array(norm['state_std']) + np.array(norm['state_mean']), l), l[:, 0], l[:, 1]); place, R = robot.frames(q)[4]; tip = robot.site_offset; out = {}
    ray = lambda b: TURN @ b[[0, 1, 5]]
    b = s['entity_box'][list(s['roles']).index('object')].numpy().astype(float); d = ray(b); d /= np.linalg.norm(d); w = R @ d; c = place + R @ CAMERA
    t = (LOW - c[2]) / w[2] if w[2] < -.05 else .4; out['piece'] = CAMERA + np.clip(t, .02, .4) * d - tip
    out['held'] = CAMERA + d * ((tip - CAMERA) @ d) - tip  # The point of the line of sight next to the jaws' middle.
    if 'destination' in s['roles']:
        g = s['entity_box'][list(s['roles']).index('destination')].numpy().astype(float); e = ray(g); e /= np.linalg.norm(e); flat = (2 * g[2] - g[6]) / 2
        S = np.array([[flat + g[3], g[4], g[7]], [g[4], flat - g[3], g[8]], [g[7], g[8], g[6]]]) / SIGHT_SCALE; wide = np.linalg.eigvalsh(S)[-1]; far = np.sqrt(max((.02 / wide) ** 2 - 1e-4, 1e-6))  # The goal is always a disk of 20 mm.
        out['goal'] = CAMERA + e * far - tip; out['away'] = out['goal'] - out['held']; out['flat'] = R.T @ [0, 0, 1.]
    return q, R, out


def fine(x):
    """Centimetres, and their waves of 1 to 30 cm."""
    x = np.atleast_2d(x) * 100; return np.concatenate([x] + [f(2 * np.pi * x / v) for v in (1, 3, 10, 30) for f in (np.sin, np.cos)], 1)


def kernel(a, b, width): return a @ b.T / a.shape[1] if width == 0 else np.exp(-(((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T) / a.shape[1]) / (2 * width ** 2))


def fit(a, y, g, b, curved=True):
    a, b = a.astype(float), b.astype(float); m, s = a.mean(0), a.std(0) + 1e-6; a, b = (a - m) / s, (b - m) / s; q, best = y.mean(0), None; names = sorted(set(g)); f = {n: i % 5 for i, n in enumerate(np.random.default_rng(1).permutation(names))}; f = np.array([f[x] for x in g])
    for width in ((0, .5, 1, 2) if curved else (0,)):
        K = kernel(a, a, width)
        for lam in (1e-3, 1e-2, 1e-1, 1, 10):
            e = sum((((K[np.ix_(f == i, f != i)] @ np.linalg.solve(K[np.ix_(f != i, f != i)] + lam * np.eye((f != i).sum()), y[f != i] - q)) + q - y[f == i]) ** 2).sum() for i in range(5))
            if best is None or e < best[0]: best = e, width, lam
    _, width, lam = best; return kernel(b, a, width) @ np.linalg.solve(kernel(a, a, width) + lam * np.eye(len(a)), y - q) + q


def tell(name, guess, y, p, own):
    e, y, p = np.linalg.norm(guess - y, axis=1)[own], y[own], np.array(p)[own]; by = defaultdict(list); [by[x].append(v) for x, v in zip(p, e)]; k = list(by); d = [np.median(np.concatenate([by[k[j]] for j in rng.integers(len(k), size=len(k))])) for _ in range(1000)]
    print(f"   {name:46} typical error {np.median(e):5.1f} mm [{np.percentile(d, 2.5):.1f} {np.percentile(d, 97.5):.1f}] | explained {1 - ((guess[own] - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum():+.2f} | within 5 mm {np.mean(e < 5):.2f}")


def grasps():
    kept = pickle.loads((W / 'turn/rendered.pkl').read_bytes()); jobs = {(j['view'], j['key']): j for j in json.loads(Path('/Users/matt/data/dockyard/lego-planner-takeover/results/turned-near-piece/probe-states/jobs.json').read_text())}; F = {n: np.load(W / f'turn/{n}.npz') for n in ('k', 's1000')}; D = {}
    for part in ('train', 'eval'):
        rows = []
        for i, (key, s) in enumerate(zip(kept[part]['keys'], kept[part]['samples'])):
            j = jobs.get(tuple(key))
            if not j or key[0] == 'ordinary': continue
            t = load_trajectory(Path(j['folder'].replace('/mnt/data/', '/Users/matt/data/dockyard/'))); t._robots = ROOT / 'data/robot'; robot, l = robot_of(t), np.asarray(t.joint_limits); tick = int(t.observation_ticks[j['frame']]); close = np.flatnonzero(t['tick_phase'][tick:] == 'close')
            if not len(close): continue
            q, R, G = geometry(s, robot, l); off = R.T @ (robot.hand(t['tick_joint_positions_rad'][tick + close[0]]) - robot.hand(t['tick_joint_positions_rad'][tick])) * 1e3
            if np.linalg.norm(off) > 60: continue
            b = s['entity_box'][list(s['roles']).index('object')].numpy(); joints = s['history_state'].numpy()[-1]
            rows.append(dict(i=i, y=off, pile=t.doc['pile_id'], raw=np.r_[b, joints], fine=np.r_[fine(G['piece'])[0], R.T @ [0, 0, 1.], joints], plain=np.r_[G['piece'] * 100, R.T @ [0, 0, 1.], joints], both=np.r_[b, G['piece'] * 100, joints], straight=G['piece'] * 1e3))
        D[part] = rows
    y, Y, g, G = (np.array([r[k] for r in D[p]]) for k, p in (('y', 'train'), ('y', 'eval'), ('pile', 'train'), ('pile', 'eval'))); size = np.linalg.norm(Y, axis=1); own = (size >= 3) & (size <= 40)
    print(f'GRASPS, way left to the closing place, fitted on {len(y)} training states ({len(set(g))} piles), judged on {own.sum()} evaluation states 3-40 mm away ({len(set(G[own]))} piles)'); tell('guessing the mean', np.tile(y.mean(0), (len(Y), 1)), Y, G, own)
    tell('the piece\'s computed middle, no fit', np.array([r['straight'] for r in D['eval']]), Y, G, own)
    for title, key in (('(a) box numbers as they are + joints', 'raw'), ('(b) centimetres and waves + joints', 'fine'), ('    centimetres only + joints', 'plain'), ('    both', 'both')):
        for curved in (True, False): tell(title + ('' if curved else ', straight fit'), fit(np.array([r[key] for r in D['train']]), y, g, np.array([r[key] for r in D['eval']]), curved), Y, G, own)
    for n in F:
        for key, title in (('object', '(c) piece token'), ('action', '(d) action part, first 0.5 s'), ('late', '(d) action part, last 0.5 s')): tell(f'{n}: {title}', fit(F[n][f'train_{key}'][[r['i'] for r in D['train']]], y, g, F[n][f'eval_{key}'][[r['i'] for r in D['eval']]]), Y, G, own)


def goals():
    rows, F = [], defaultdict(list)
    extra = {n: pickle.loads(p.read_bytes()) for n in ('k', 's1000') if (p := W / f'draws-goal/{n}-tokens.pkl').exists()}
    for s in ('close', 'closemore'):
        kept = pickle.loads((W / s / 'rendered.pkl').read_bytes())[s]
        for i, (row, x) in enumerate(zip(kept['rows'], kept['samples'])):
            t = load_trajectory(W / f'near-{s}/trajectories' / row['trajectory']); robot, l = robot_of(t), np.asarray(t.joint_limits); q, R, G = geometry(x, robot, l); g = t.doc['correction']['from_goal_mm']; goal = np.asarray(t.command['goal_xy']); u = goal / np.linalg.norm(goal)
            need = -(g['out'] * u + g['side'] * np.array([-u[1], u[0]])); boxes = [x['entity_box'][list(x['roles']).index(r)].numpy() for r in ('object', 'destination')]; joints = x['history_state'].numpy()[-1]; up = R.T @ [0, 0, 1.]; flat = (R @ G['away'])[:2] * 1e3; turned = R[:2].T @ need
            rows.append(dict(y=need, jaw=turned, pile=t.doc['pile_id'], raw=np.r_[boxes[0], boxes[1], joints], goalraw=np.r_[boxes[1], joints], fine=np.r_[fine(G['away'])[0], fine(G['goal'])[0], up, joints], plain=np.r_[G['away'] * 100, G['goal'] * 100, up, joints], straight=flat, off=np.linalg.norm(need), R=R))
        for n in ('k', 's1000'): F[n, 'action'].append(np.load(W / f'{s}/{n}.npz')[f'{s}_action'])
    y, p = np.array([r['jaw'] for r in rows]), np.array([r['pile'] for r in rows]); own = np.array([5 <= r['off'] <= 30 for r in rows]); names = np.random.default_rng(2).permutation(sorted(set(p))); fold = np.array([list(names).index(x) % 10 for x in p])
    flat = np.array([r['straight'] for r in rows]); print(f'\nCLOSE GOALS, level way still to go for the held piece, {own.sum()} states 5-30 mm away on {len(set(p[own]))} piles, each pile judged by a fit on the others'); tell('guessing the mean', np.tile(y.mean(0), (len(y), 1)), y, p, own)
    tell('goal less piece as computed, no fit', flat, np.array([r['y'] for r in rows]), p, own)

    def cross(x, curved=True):
        out = np.zeros_like(y)
        for i in range(10): out[fold == i] = fit(x[fold != i], y[fold != i], p[fold != i], x[fold == i], curved)
        return out
    for title, key in (('(a) box numbers as they are + joints', 'raw'), ('    goal\'s alone + joints', 'goalraw'), ('(b) centimetres and waves + joints', 'fine'), ('    centimetres only + joints', 'plain')):
        for curved in (True, False): tell(title + ('' if curved else ', straight fit'), cross(np.array([r[key] for r in rows]), curved), y, p, own)
    for n in ('k', 's1000'):
        for key, title in (('goal', '(c) goal token'), ('piece', '(c) piece token'), ('two', '(c) both tokens')):
            if n in extra: x = extra[n]; tell(f'{n}: {title}', cross(np.concatenate([x['goal'], x['piece']], 1) if key == 'two' else x[key]), y, p, own)
        tell(f'{n}: (d) action part, first 0.5 s', cross(np.concatenate(F[n, 'action'])), y, p, own)


if __name__ == '__main__':
    if 'goals' not in sys.argv: grasps()
    goals()
