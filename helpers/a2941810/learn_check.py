"""DOES THE LOOP LEARN ITS LESSONS (262ce8a1, Jan 1 09:45Z)? Planned closings of the means of steps 390 and 880 on
  taught    40 distance sets of which every answer was drawn 3 times or more between 390 and 880 (none before 390: the first set was drawn then)
  untaught  the 58 held-back sets, same kind and makers, never drawn, other piles
First decision moment of each answer, four noises. Against the planner's own closing in that answer: way off in mm (height, beside), turn (half-turn twin counted), row of the closing.
RIGHT = within 6 mm and 12 degrees. IN TIME = closes within 5 rows of the planner's.
FIXED BEFORE MEASURING, on RIGHT, ranges over sets: G = share at 880 minus share at 390.
  hardly learns:        G(taught) under 10 points
  learns by heart:      G(taught) - G(untaught) at least 15 points and its 95% range above 0
  carries over:         G(untaught) at least 10 points and its range above 0, and not by heart; then plays that stand still mean: lessons do not match the states it meets
  else:                 said as it is, no class
usage: learn_check.py prepare | ask STEP | show"""
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np

import byheart as b

W, FILE, NAME = Path(__file__).parent, Path(__file__).with_name('learn-taught.pkl'), 'learn-taught-1'
F = b.ROOT / 'outputs/loop-1-fork-390'


def prepare():
    import rl_sft
    from so101.control_model.blind_grasps import first_good_frames
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches
    import loop_publish
    old, new = (json.loads((F / f).read_text()) for f in ('fresh.json', 'fresh-880.json'))
    held, lines = set(json.loads((W / 'held-sets.json').read_text())['piles']), {}
    by = {a['trajectory']: a for f in ('answered', 'answered-held') for a in map(json.loads, (b.P / f'loop/{f}.jsonl').read_text().splitlines())}
    for rid, a in new['about'].items():
        if a.get('line'):
            lines.setdefault(a['line'], []).append((a['trajectory'], new['drawn'].get(rid, 0) - old['drawn'].get(rid, 0)))
    good = sorted(k for k, own in lines.items() if min(n for _, n in own) >= 3 and own[0][0].split('/')[0] not in held)
    chosen = [good[i] for i in np.random.default_rng(0).permutation(len(good))[:40]]
    rows = [dict(by[t], set=k, drawn=n) for k in chosen for t, n in lines[k]]
    if not (rl_sft.DATA / 'corrections' / NAME).exists():
        (W / f'{NAME}.json').write_text(json.dumps(rows))
        was, sys.argv = sys.argv, ['', NAME, str(W / f'{NAME}.json')]
        loop_publish.main()
        sys.argv = was
    norm = json.loads((F / 'weights-880-mean/metadata.json').read_text())['normalization']
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer=rl_sft.RENDERER)
    provider.seen = Errors()

    def make(root, excluded=()):
        found = EntityTrajectoryDataset(root, 50, 4, 4, normalization=norm, excluded_sources=excluded, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
        found.target_mask, found.open_table = True, 1.
        return found
    made = CorrectionBatches(rl_sft.DATA / f'corrections/{NAME}/sft', make, seed=0, workers=1, renderer=rl_sft.RENDERER)
    made.bridge.ds.blind_grasps = first_good_frames([W / f'blind-{NAME}/corrections.json'])
    of, out = {}, []
    for key, (_, _, segment, _, _) in made.snapshot.data.items():
        of.setdefault(made.snapshot.view.report['recordings'][made.snapshot.segments[segment][0]['recording_id']]['trajectory'], []).append(key)
    jobs = [(t, min(own, key=lambda key: int(key.rsplit(':', 1)[1]))) for t, own in sorted(of.items())]
    for low in range(0, len(jobs), 16):
        for (t, key), packet in zip(jobs[low:low + 16], made.packets([key for _, key in jobs[low:low + 16]])):
            out.append(dict(name=t, set=by[t]['line'], frame=int(key.rsplit(':', 1)[1]), sample={k: (v.numpy() if hasattr(v, 'numpy') else v) for k, v in packet['sample'].items()}))
    made.close()
    FILE.write_bytes(pickle.dumps(out))
    print('READY', len(out), 'answers of', len({o['set'] for o in out}), 'sets;', len(good), 'sets were to choose from; drawn on average', round(float(np.mean([r['drawn'] for r in rows])), 2))


def states():
    """Both groups, with the planner's own closing of each answer."""
    from so101.trajectory_data import decode_actions, decode_joints, load_trajectory
    from wrist_side import pose
    NORM = json.loads((F / 'weights-880-mean/metadata.json').read_text())['normalization']
    found = [dict(r, group='taught') for r in pickle.loads(FILE.read_bytes())]
    first = {}
    for f in ('held-sets-1.pkl', 'held-sets-2.pkl'):
        for r in pickle.loads((W / f).read_bytes()):
            if r['name'] not in first or r['frame'] < first[r['name']]['frame']:
                first[r['name']] = dict(r, group='untaught', part=f)
    lines = {a['trajectory']: a for f in ('loop/answered.jsonl', 'loop/answered-held.jsonl', 'work/sight-sets/EVALUATION-ONLY-distance-sets.jsonl') for a in map(json.loads, (b.P / f).read_text().splitlines()) if a.get('frames')}
    for r in found + list(first.values()):
        folder = next(x for x in (b.P / 'loop/answered/trajectories' / r['name'], b.P / 'work/sight-sets/EVALUATION-ONLY-distance-sets/trajectories' / r['name']) if (x / 'trajectory.json').exists())
        t, a = load_trajectory(folder), lines[r['name']]
        q = np.asarray(t['joint_positions_rad'], float)
        # CORRECTED Jan 1 11:25Z: the measure was the hand's MEASURED place in the frame 'closes'; a plan consists of ORDERS, which run ahead of the hand, and its closing is found about 8 rows later.
        # So the planner's own answer was RIGHT in only 37%. Now the planner's answer is read exactly as the model's is: from the actions of the lesson.
        h = (np.asarray(r['sample']['history_action'])[-1] * np.asarray(NORM['action_std']) + np.asarray(NORM['action_mean'])).astype(np.float32)
        plan = decode_joints(decode_actions(np.asarray(r['sample']['actions'], np.float32), h, NORM), np.asarray(t.joint_limits))
        k = min(int(b.closes(plan)), 49)
        yield dict(name=r['name'], set=r['set'], group=r['group'], frame=r['frame'], sample=r['sample'], limits=np.asarray(t.joint_limits), hand=np.asarray(b.p.hand(plan[k]), float), now=np.asarray(b.p.hand(q[r['frame']]), float), pose=pose(plan[k]), row=int(b.closes(plan)))


def ask(step, raw=None):
    import torch
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import NEEDED, BatchPolicy
    from so101.trajectory_data import decode_actions, decode_joints
    from wrist_side import beside, pose
    torch.mps.set_per_process_memory_fraction(5e9 / torch.mps.recommended_max_memory())
    rows, loaded = list(states()), load_entity_checkpoint(F / f'weights-{step}-mean' if str(step).isdigit() else b.ROOT / 'outputs' / step, 'mps')
    if raw:  # The weights themselves, not their running mean, from a saved state.
        found, own = torch.load(raw, map_location='cpu', weights_only=False, mmap=True), dict(loaded[0].named_parameters())
        with torch.no_grad():
            for k, v in found['learned'].items():
                own[k].copy_(v.to(own[k]))
        step = f"{found['step']}-raw"
        del found
    loaded[0].float().eval()
    s, policy, out = loaded[2], BatchPolicy(loaded, sizes=(4,)), [dict({k: v for k, v in r.items() if k in ('name', 'set', 'group', 'frame', 'row')}, way=1e3 * float(np.linalg.norm(r['hand'] - r['now'])), plans=[]) for r in rows]
    for low in range(0, len(rows), 4):
        own = rows[low:low + 4]
        for n in range(4):
            chunks = policy.decide([{k: r['sample'][k] for k in NEEDED if k in r['sample']} for r in own], [n] * len(own))[0]
            for i, r in enumerate(own):
                h = (np.asarray(r['sample']['history_action'])[-1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])).astype(np.float32)
                plan = decode_joints(decode_actions(np.asarray(chunks[i], np.float32), h, s), r['limits'])
                k = int(b.closes(plan))
                off = 1e3 * (np.asarray(b.p.hand(plan[min(k, 49)]), float) - r['hand'])
                out[low + i]['plans'].append([k, float(off[2]), float(np.hypot(*off[:2])), float(beside(pose(plan[min(k, 49)]), r['pose']))])
    (W / f"learn-{str(step).replace('/', '-')}.json").write_text(json.dumps(out))
    print('ASKED', step, len(out), {g: sum(o['group'] == g for o in out) for g in ('taught', 'untaught')})


def show():
    data = {n: [r for r in json.loads((W / f'learn-{n}.json').read_text()) if r['row'] < 48] for n in (390, 880)}
    assert [r['name'] for r in data[390]] == [r['name'] for r in data[880]]
    rng, group, sets = np.random.default_rng(0), np.array([r['group'] for r in data[390]]), np.array([r['set'] for r in data[390]])
    tests = {'RIGHT (6 mm, 12 deg)': lambda r, p: np.hypot(p[1], p[2]) <= 6 and p[3] <= 12 and p[0] < 50, 'within 10 mm, 20 deg': lambda r, p: np.hypot(p[1], p[2]) <= 10 and p[3] <= 20 and p[0] < 50, 'IN TIME (5 rows)': lambda r, p: abs(p[0] - r['row']) <= 5, 'never closes': lambda r, p: p[0] >= 50}
    print({g: f"{(group == g).sum()} answers, {len(set(sets[group == g]))} sets, way to go {np.median([r['way'] for r, x in zip(data[390], group) if x == g]):.0f} mm, closes in row {np.median([r['row'] for r, x in zip(data[390], group) if x == g]):.0f}" for g in ('taught', 'untaught')})
    for name, f in tests.items():
        v = {n: np.array([np.mean([f(r, p) for p in r['plans']]) for r in data[n]]) for n in data}
        gain, spread = v[880] - v[390], {}
        for g in ('taught', 'untaught'):
            own = [np.flatnonzero((sets == x) & (group == g)) for x in sorted(set(sets[group == g]))]
            spread[g] = np.array([gain[np.concatenate([own[i] for i in rng.integers(len(own), size=len(own))])].mean() for _ in range(2000)])
            print(f"{name:22} {g:9} {v[390][group == g].mean():.0%} -> {v[880][group == g].mean():.0%}, gain {gain[group == g].mean():+.0%} (95% {np.percentile(spread[g], 2.5):+.0%} to {np.percentile(spread[g], 97.5):+.0%})")
        both = spread['taught'] - spread['untaught']
        print(f"{'':22} taught minus untaught, gain {gain[group == 'taught'].mean() - gain[group == 'untaught'].mean():+.0%} (95% {np.percentile(both, 2.5):+.0%} to {np.percentile(both, 97.5):+.0%})")
    for g in ('taught', 'untaught'):
        for n in data:
            p = np.array([x for r, k in zip(data[n], group) if k == g for x in r['plans'] if x[0] < 50])
            print(f'{g:9} {n}: median height off {np.median(np.abs(p[:, 1])):.1f} mm, beside {np.median(p[:, 2]):.1f} mm, turn {np.median(p[:, 3]):.0f} deg')
    for low, high in ((0, 15), (15, 30), (30, 99)):
        line = []
        for g in ('taught', 'untaught'):
            k = [i for i, r in enumerate(data[390]) if low <= r['way'] < high and group[i] == g]
            line.append(f"{g} ({len(k)}) " + ' -> '.join(f"{np.mean([np.mean([tests['RIGHT (6 mm, 12 deg)'](data[n][i], p) for p in data[n][i]['plans']]) for i in k]):.0%}" for n in data) if k else f'{g} none')
        print(f'way to go {low}-{high} mm, RIGHT:', ' | '.join(line))


if __name__ == '__main__':
    dict(prepare=prepare, ask=lambda: ask(*sys.argv[2:]), show=show)[sys.argv[1]]()
