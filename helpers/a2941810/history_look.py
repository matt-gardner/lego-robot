"""Only the past differs: how much of the planner's way is then done? CPU. usage: history_look.py"""
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    from near_look import *
sd = np.array(json.load(open(ROOT / 'outputs/entity-sft-corrections-1/training/kept/012363/metadata.json'))['normalization']['state_std'])
S = kept['eval']['samples']; still = np.array([np.abs((s['history_state'].numpy()[-1] - s['history_state'].numpy()[0]) * sd)[:5].max() < .3 for s in S])
J = []
for i, row in enumerate(kept['eval']['rows']):
    t = load_trajectory(W / 'near-eval/trajectories' / row['trajectory']); J.append((robot_of(t), np.asarray(t.joint_limits)))
hand = lambda i, q: J[i][0].hand(np.clip(decode_joints(np.asarray(q, float), J[i][1]), J[i][1][:, 0], J[i][1][:, 1]))
for n in ('k', 's1000'):
    f = W / f'history/{n}-plans.npz'
    if not f.exists(): continue
    z = np.load(f); kinds = [k[6:] for k in z.files if k.startswith('plans ')]; way = {}
    for kind in kinds:
        P = z[f'plans {kind}']
        way[kind] = np.array([np.mean([[parts(hand(i, P[d][i][k]), hand(i, found['k']['eval_wanted'][i][0])) for k in ROWS] for d in range(len(P))], 0) for i in range(len(rows))])
    for title, m in (('standing, way 3-40 mm', still & (size >= 3) & (size < 40)), ('moving, way 3-40 mm', ~still & (size >= 3) & (size < 40)), ('standing, way over 40 mm', still & (size >= 40))):
        idx = np.flatnonzero(m)
        if len(idx) < 5: continue
        by = defaultdict(list); [by[rows[i]['pile']].append(i) for i in idx]; keys = list(by); draws = [np.concatenate([by[keys[j]] for j in rng.integers(len(keys), size=len(keys))]) for _ in range(1000)]
        want = np.array([r['want'] for r in rows]); g = lambda w, ix, t: (w[ix, t] * want[ix, 2]).sum() / (want[ix, 2] ** 2).sum()
        print(f"{n} | {title}, {len(idx)} states, {len(keys)} piles; planner 0.5/1.0 s {g(want, idx, 0):.2f} {g(want, idx, 1):.2f}")
        for kind in kinds:
            v = [g(way[kind], d, 0) for d in draws]; c = [g(way[kind], d, 0) - g(way['as it was'], d, 0) for d in draws]
            print(f"    past {kind:10} 0.5 s {g(way[kind], idx, 0):+.2f} [{np.percentile(v, 2.5):+.2f} {np.percentile(v, 97.5):+.2f}], change [{np.percentile(c, 2.5):+.2f} {np.percentile(c, 97.5):+.2f}] | 1.0 s {g(way[kind], idx, 1):+.2f} | 1.7 s {g(way[kind], idx, 2):+.2f} | hand moves in 0.5 s, median {np.median(np.linalg.norm(way[kind][idx, 0], axis=1)):.1f} mm")
