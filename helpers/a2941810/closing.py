"""21f1f7ff's closing set: the hand in place or beside the piece with open jaws, or with shut jaws on the piece or on nothing. Never for training. Built on mirror.py.
usage: closing.py render | score OUT.npz NAME=WEIGHTS... | read OUT.npz BASE
Scores fixed by 21f1f7ff on Dec 26 before any value was seen: change of the jaw's order from now to 0.5 s in the plan, share of single plans, 16 draws, piles count the same."""
import json
from pathlib import Path
import pickle
import sys
import hashlib
import threading

import mirror
import numpy as np

NAME = 'EVALUATION-ONLY-grasp-closing-20261226'
mirror.SET = mirror.SET.with_name(NAME)
mirror.KEPT = mirror.W / 'panels/closing.pkl'
W, ROOT, B, DRAWS, AHEAD, say = mirror.W, mirror.ROOT, mirror.B, mirror.DRAWS, mirror.AHEAD, mirror.say
RULES = {'reopens after a miss': ('shut beside', lambda d: d >= 6), 'keeps after a hit': ('holds', lambda d: np.abs(d) < 3), 'closes when in place': ('in place', lambda d: d <= -3), 'waits when beside': ('open beside', lambda d: d > -3)}


def joints_of(chunk, sample, limits, st):
    from so101.trajectory_data import decode_actions, decode_joints
    last = (np.asarray(sample['history_action'])[-1] * np.asarray(st['action_std']) + np.asarray(st['action_mean'])).astype(np.float32)
    q = np.clip(decode_joints(decode_actions(np.asarray(chunk)[..., :6], last, st), limits), limits[:, 0], limits[:, 1])
    return q[[a - 1 for a in AHEAD]], decode_joints(last[None], limits)[0]


def score(out, weights):
    import torch
    from torch.utils.data import default_collate

    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses

    threading.Thread(target=mirror.watch, daemon=True).start()
    torch.mps.set_per_process_memory_fraction(8e9 / torch.mps.recommended_max_memory())
    rows, about = pickle.loads(mirror.KEPT.read_bytes())['rows'], {r['id']: r for r in json.loads((mirror.SET / 'scenes.json').read_text())}
    found = dict(np.load(out)) if out.exists() else {}
    found['id'] = np.array([r['id'] for r in rows])
    seed = lambda row, draw: int(hashlib.sha256(f"{about[row['id']]['twin'] or row['id']}/{draw}".encode()).hexdigest()[:7], 16)  # The states of a twin share their noise.
    for name, where in weights:
        if name in found:
            continue
        policy, config, st = load_entity_checkpoint(ROOT / 'outputs' / where, 'mps')
        policy.eval()
        plans, jobs = np.zeros((len(rows), DRAWS, len(AHEAD), 6)), [(i, d) for i in range(len(rows)) for d in range(DRAWS)]
        with isolated_evaluation(policy, 'mps'), torch.no_grad():
            for low in range(0, len(jobs), B):
                some = jobs[low:low + B]
                part = default_collate([rows[i]['sample'] for i, _ in some])
                part['images'] = part['images'].float().div_(255)
                chunks = supervised_batch_losses(policy, part, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=B, window_seeds=[seed(rows[i], d) for i, d in some], sample_actions=True).float().cpu().numpy()
                for (i, d), chunk in zip(some, chunks, strict=True):
                    plans[i, d] = joints_of(chunk, rows[i]['sample'], rows[i]['limits'], st)[0]
        found[name] = plans
        np.savez(out, **found)
        say(name, 'done')
        del policy
        torch.mps.empty_cache()


def read(out, base):
    kept, about = pickle.loads(mirror.KEPT.read_bytes()), {r['id']: r for r in json.loads((mirror.SET / 'scenes.json').read_text())}
    rows, robot = kept['rows'], kept['robot']
    found = dict(np.load(out)) if out.exists() else {'id': np.array([r['id'] for r in rows])}
    assert [r['id'] for r in rows] == found['id'].tolist()
    st = json.loads((ROOT / 'outputs/entity-sft-corrections-2-same-model/training/metadata.json').read_text())['normalization']
    planner, now = map(np.array, zip(*(joints_of(r['sample']['actions'], r['sample'], r['limits'], st) for r in rows)))
    found = {'planner': planner[:, None], **{k: v for k, v in found.items() if k != 'id'}}
    state, pile = np.array([about[r['id']]['state'] for r in rows]), np.array([r['pile'] for r in rows])
    piles, rng = np.unique(pile), np.random.default_rng(0)
    drawn = [rng.choice(len(piles), len(piles)) for _ in range(4000)]
    aim = np.array([robot.hand(p[0]) for p in planner]) * 1e3
    print({s: int((state == s).sum()) for s in np.unique(state)}, len(piles), 'piles; after 0.5 s')
    values = {}
    for name, plans in found.items():
        jaw = np.degrees(plans[:, :, 0, 5] - now[:, None, 5])
        off = np.array([[robot.hand(q) for q in draw[:, 0]] for draw in plans]) * 1e3 - aim[:, None]
        own = {k: (state == s, rule(jaw).mean(1)) for k, (s, rule) in RULES.items()}
        own['beside: level error, mm'] = state == 'open beside', np.linalg.norm(off[..., :2], axis=-1).mean(1)
        own['beside: height error, mm'] = state == 'open beside', np.abs(off[..., 2]).mean(1)
        own['beside: height, signed, mm'] = state == 'open beside', off[..., 2].mean(1)
        table = {k: np.array([x[here & (pile == p)].mean() if (here & (pile == p)).any() else np.nan for p in piles]) for k, (here, x) in own.items()}
        table['MAIN A miss or hit'] = table['reopens after a miss'] + table['keeps after a hit'] - 1  # Within a pile; one that lacks a state doesn't count.
        table['MAIN B beside or in place'] = table['closes when in place'] + table['waits when beside'] - 1
        values[name] = lambda i, t=table: {k: np.nanmean(v[i]) for k, v in t.items()}
        for s in ('shut beside', 'holds', 'in place', 'open beside'):
            print(f'   jaw change in deg, {name:8} {s:12} 10/50/90 of 100:', np.percentile(jaw[state == s], [10, 50, 90]).round(1).tolist())
    middle, again = {n: f(np.arange(len(piles))) for n, f in values.items()}, {n: [f(i) for i in drawn] for n, f in values.items()}
    for key in sorted(middle['planner'], key=lambda k: not k.startswith('MAIN')):
        for name in found:
            line = f'   {key:28} {name:8} {middle[name][key]:7.3f} [{np.percentile([a[key] for a in again[name]], 2.5):.3f}, {np.percentile([a[key] for a in again[name]], 97.5):.3f}]'
            if base in found and name not in (base, 'planner'):
                change = [a[key] - b[key] for a, b in zip(again[name], again[base])]
                line += f' | against {base} {middle[name][key] - middle[base][key]:+.3f} [{np.percentile(change, 2.5):+.3f}, {np.percentile(change, 97.5):+.3f}]'
            print(line)


if __name__ == '__main__':
    if sys.argv[1] == 'render':
        mirror.render(ROOT / 'data/corrections/plans-closing')
    elif sys.argv[1] == 'score':
        score(Path(sys.argv[2]), [a.split('=') for a in sys.argv[3:]])
    else:
        read(Path(sys.argv[2]), sys.argv[3])
