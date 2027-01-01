"""21f1f7ff's mirror set: scenes in which only the piece's lie differs, each with a lie to stay at and one to turn for. Never for training.
usage: mirror.py render                     CPU, once
       mirror.py score OUT.npz NAME=WEIGHTS...   one GPU program; ends itself above 11 GB, below 30% free, at +500 MB swap or at rollouts_off
       mirror.py read OUT.npz BASE            CPU: stays, turns, follows; every pile counts the same; ranges over piles"""
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import threading
import time

sys.path[:0] = [__import__('os').environ['CHECKOUTS'] + '/lego-robot-next/src']
import numpy as np

W, ROOT, B, DRAWS, AHEAD = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), 8, 16, (15, 30, 50)
SET = Path(os.environ['LEGO_PLANNER']) / 'corrections/EVALUATION-ONLY-grasp-mirror-20261226'
KEPT = W / 'panels/mirror.pkl'
say = lambda *a: print(time.strftime('%T'), *a, flush=True)
half = lambda d: (d + 90) % 180 - 90  # The jaws grip the same after half a turn.


def render(own=ROOT / 'data/corrections/plans-mirror'):
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import EVALUATION, CorrectionBatches, open_main, publish_corrections
    from so101.off_path import robot_of

    base = ROOT / 'outputs/entity-sft-corrections-2-same-model/training'
    config = EntityModelConfig(**json.loads((base / 'entity_config.json').read_text()))
    norm = json.loads((base / 'metadata.json').read_text())['normalization']
    for folder in sorted(SET.resolve().glob('trajectories/pile_*/traj_*')):
        link = own / 'trajectories' / folder.parent.name / folder.name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(folder.resolve())
    view, skipped = publish_corrections(own, open_main(ROOT / 'data'), evaluation=True)
    say(len(view.report['corrections']), 'accepted, left out', skipped)
    make = lambda where: EntityTrajectoryDataset(where, 50, config.history_steps, config.max_entities, normalization=norm, wrist_rgb_provider=object(), current_rgb_only=True, box_sights=config.box_sights)
    batches = CorrectionBatches(own / 'sft', make, seed=0, workers=1, renderer={'samples': 256}, use=EVALUATION)
    try:
        entries, rows, keys, robot = batches.snapshot.view.report['corrections'], [], [], None
        for key, (_, _, segment, _, _) in sorted(batches.snapshot.data.items()):
            rid = batches.snapshot.segments[segment][0]['recording_id']
            if int(key.rsplit(':', 1)[1]) == entries[rid]['decision_frame']:
                where = batches.snapshot.view.report['recordings'][rid]['trajectory']
                t = batches.snapshot.view.trajectory(where)
                robot = robot or robot_of(t)
                keys.append(key)
                rows.append(dict(id=where.split('/')[1], pile=where.split('/')[0], limits=np.asarray(t.joint_limits)))
        for row, packet in zip(rows, batches.packets(keys), strict=True):
            row['sample'] = packet['sample']
    finally:
        batches.close()
    part = KEPT.with_suffix('.part')
    part.write_bytes(pickle.dumps(dict(rows=rows, robot=robot)))
    part.replace(KEPT)
    say(len(rows), 'rendered')


def watch():
    import psutil
    from so101.control_model.dense_render_memory import footprint

    last, free, swap = 0, 100, psutil.swap_memory().used
    while True:
        if time.time() - last > 2:
            last, free = time.time(), int(subprocess.run(['memory_pressure'], capture_output=True, text=True).stdout.rsplit(':', 1)[1].strip(' %\n'))
        used, grown = footprint(os.getpid()) / 1e9, (psutil.swap_memory().used - swap) / 1e6
        why = f'{used:.1f} GB' if used > 11 else f'only {free}% free' if free < 30 else 'swap' if grown > 500 else 'asked to stop' if (W / 'rollouts_off').exists() else None
        if why:
            say('STOP:', why)
            os._exit(3)
        time.sleep(.25)


def score(out, weights):
    import torch
    from torch.utils.data import default_collate

    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses
    from so101.trajectory_data import decode_actions, decode_joints

    threading.Thread(target=watch, daemon=True).start()
    torch.mps.set_per_process_memory_fraction(8e9 / torch.mps.recommended_max_memory())
    kept, about = pickle.loads(KEPT.read_bytes()), {r['id']: r for r in json.loads((SET / 'scenes.json').read_text())}
    rows, robot = kept['rows'], kept['robot']
    way = lambda q: np.degrees(np.arctan2(*[robot.frames(q)[4][1][i, 0] for i in (1, 0)]))
    found = dict(np.load(out)) if out.exists() else {}
    found['id'] = np.array([r['id'] for r in rows])
    seed = lambda row, draw: int(hashlib.sha256(f"{about[row['id']]['scene']}/{draw}".encode()).hexdigest()[:7], 16)  # The lies of a scene share their noise.
    for name, where in weights:
        if name in found:
            continue
        policy, config, st = load_entity_checkpoint(ROOT / 'outputs' / where, 'mps')
        policy.eval()
        turns, jobs = np.zeros((len(rows), DRAWS, len(AHEAD))), [(i, d) for i in range(len(rows)) for d in range(DRAWS)]
        with isolated_evaluation(policy, 'mps'), torch.no_grad():
            for low in range(0, len(jobs), B):
                some = jobs[low:low + B]
                part = default_collate([rows[i]['sample'] for i, _ in some])
                part['images'] = part['images'].float().div_(255)
                chunks = supervised_batch_losses(policy, part, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=B, window_seeds=[seed(rows[i], d) for i, d in some], sample_actions=True).float().cpu().numpy()
                for (i, d), chunk in zip(some, chunks, strict=True):
                    limits = rows[i]['limits']
                    last = (np.asarray(rows[i]['sample']['history_action'])[-1] * np.asarray(st['action_std']) + np.asarray(st['action_mean'])).astype(np.float32)
                    q = np.clip(decode_joints(decode_actions(chunk, last, st), limits), limits[:, 0], limits[:, 1])
                    begin = way(decode_joints(last[None], limits)[0])
                    turns[i, d] = [half(way(q[a - 1]) - begin) for a in AHEAD]
        found[name] = turns
        np.savez(out, **found)
        say(name, 'done')
        del policy
        torch.mps.empty_cache()


def read(out, base):
    found, about = dict(np.load(out)), {r['id']: r for r in json.loads((SET / 'scenes.json').read_text())}
    rows, rng = [about[i] for i in found['id']], np.random.default_rng(0)
    column = lambda key: np.array([r[key] for r in rows])
    pile, scene, part, stay = map(column, ('pile', 'scene', 'part', 'stay'))
    planner = {0: column('after_half_s').astype(float), 1: column('after_one_s').astype(float)}
    piles = np.unique(pile)
    draws = [rng.choice(len(piles), len(piles)) for _ in range(4000)]

    def per_pile(x, own):
        """[top, bottom] of each pile, so that a mean over piles or a slope with equal piles can be drawn again."""
        random = x.std(1)
        middle = np.degrees(np.angle(np.exp(2j * np.radians(x)).mean(1))) / 2
        rows_ = {'stays: plans over 10 deg': [], 'stays: plans over 20 deg': [], 'stays: spread, deg': [], 'turns: share made': [], 'follows the lie': []}
        for p in piles:
            here = own & (pile == p)
            s, t = here & stay, here & ~stay
            rows_['stays: plans over 10 deg'].append((np.mean(np.abs(x[s]) > 10), 1.) if s.any() else (0., 0.))
            rows_['stays: plans over 20 deg'].append((np.mean(np.abs(x[s]) > 20), 1.) if s.any() else (0., 0.))
            rows_['stays: spread, deg'].append((random[s].mean(), 1.) if s.any() else (0., 0.))
            want = planner[1][t]
            rows_['turns: share made'].append((np.mean(half(middle[t]) * want), np.mean(want ** 2)) if t.any() else (0., 0.))
            top, bottom = [], []
            for name in np.unique(scene[here]):
                i = np.flatnonzero(here & (scene == name))
                for a in range(len(i)):
                    for b in range(a):
                        want = planner[1][i[a]] - planner[1][i[b]]  # Both are turns from the same hand, so they are compared as they are.
                        if abs(want) >= 10:
                            top.append(np.mean(x[i[a]] - x[i[b]]) * want)
                            bottom.append(want ** 2)
            rows_['follows the lie'].append((np.mean(top), np.mean(bottom)) if top else (0., 0.))
        return {k: np.array(v) for k, v in rows_.items()}

    names = [k for k in found if k != 'id']
    for where in ('near', 'far'):
        own = part == where
        print(f"== {where}: {len(np.unique(scene[own]))} scenes, {len(np.unique(pile[own]))} piles, {own.sum()} lies ({(own & stay).sum()} to stay at); after 1 s")
        parts = {n: per_pile(found[n][:, :, 1], own) for n in names}
        for key in parts[names[0]]:
            value = lambda n, i: parts[n][key][i, 0].sum() / max(parts[n][key][i, 1].sum(), 1e-9)
            for n in names:
                line = f'   {key:26} {n:9} {value(n, np.arange(len(piles))):7.3f} [{np.percentile([value(n, i) for i in draws], 2.5):.3f}, {np.percentile([value(n, i) for i in draws], 97.5):.3f}]'
                if n != base and base in names:
                    change = [value(n, i) - value(base, i) for i in draws]
                    line += f' | against {base} {value(n, np.arange(len(piles))) - value(base, np.arange(len(piles))):+.3f} [{np.percentile(change, 2.5):+.3f}, {np.percentile(change, 97.5):+.3f}]'
                print(line)


if __name__ == '__main__':
    if sys.argv[1] == 'render':
        render()
    elif sys.argv[1] == 'score':
        score(Path(sys.argv[2]), [a.split('=') for a in sys.argv[3:]])
    else:
        read(Path(sys.argv[2]), sys.argv[3])
