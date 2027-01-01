"""Does the hand turn at random, or where it should? Late starts of the 106 (validation), one per start, with the inputs the player saved: the turn of every draw after 0.5, 1 and 1.67 s, beside the recording's turn.
usage: turn_split.py OUT.npz NAME=WEIGHTS...   One GPU program, nothing rendered; ends itself above 11 GB, below 30% free, at +500 MB swap or at rollouts_off. Finished weights stay."""
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import threading
import time

sys.path[:0] = ['/Users/matt/lego-robot-next/src']
import numpy as np
import psutil
import torch
from torch.utils.data import default_collate

from so101.control_model.dense_render_memory import footprint
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses
from so101.trajectory_data import decode_actions, decode_joints, load_trajectory

W, ROOT, B, DRAWS, AHEAD = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), 8, 16, (15, 30, 50)
F, out, swap = W / 'validation/r2-old', Path(sys.argv[1]), psutil.swap_memory().used


def watch():
    last, free = 0, 100
    while True:
        if time.time() - last > 2:
            last, free = time.time(), int(subprocess.run(['memory_pressure'], capture_output=True, text=True).stdout.rsplit(':', 1)[1].strip(' %\n'))
        used, grown = footprint(os.getpid()) / 1e9, (psutil.swap_memory().used - swap) / 1e6
        why = f'{used:.1f} GB' if used > 11 else f'only {free}% free' if free < 30 else 'swap' if grown > 500 else 'asked to stop' if (W / 'rollouts_off').exists() else None
        if why:
            print('STOP:', why, flush=True)
            os._exit(3)
        time.sleep(.25)


threading.Thread(target=watch, daemon=True).start()
torch.mps.set_per_process_memory_fraction(8e9 / torch.mps.recommended_max_memory())
template = pickle.loads((W / 'panels/plans-EVALUATION-ONLY-far.pkl').read_bytes())[0]['sample']
states = {}
for r in map(json.loads, open(F / 'attempts.jsonl')):
    if r['start'] in states or not r['late']:
        continue
    t, z = load_trajectory(ROOT / 'data/trajectories' / r['trajectory']), np.load(F / 'decisions' / f"{r['attempt']}.npz")
    told, tick = np.asarray(t['requested_joint_targets_rad']), r['outcome']['late_start']['tick']
    way = np.degrees(told[np.minimum(tick + np.rint(np.arange(1, 51) / 30 / .002).astype(int) - 1, len(told) - 1)][:, 4] - z['applied_before_rad'][0, 4])
    sample = dict(template, images=torch.from_numpy(z['images'][0]), roles=[str(x) for x in z['roles'][0]], task='grasp',
                  **{k: torch.from_numpy(np.asarray(z[k][0])) for k in ('history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')})
    states[r['start']] = dict(sample=sample, limits=t.joint_limits, begin=float(z['applied_before_rad'][0, 4]), way=way, offset=r['late']['offset_s'], phase=r['late']['phase'])
rows = list(states.values())
kept = dict(np.load(out)) if out.exists() else {}
# The grasps of the corrections that only judge, never trained on: each told piece is an example of its own, its needed turn is the planner's.
rendered, about = pickle.loads((W / 'score/rendered.pkl').read_bytes()), json.loads((W / 'score/states.json').read_text())
st = json.loads((ROOT / 'outputs/entity-sft-corrections-2-same-model/training/metadata.json').read_text())['normalization']
for sample, limits, moment in zip(rendered['samples'], rendered['limits'], about['moments'], strict=True):
    if sample['task'] == 'grasp':
        last = np.asarray(sample['history_action'])[-1] * np.asarray(st['action_std']) + np.asarray(st['action_mean'])
        begin = decode_joints(last[None].astype(np.float32), limits)[0, 4]
        way = np.degrees(decode_joints(decode_actions(np.asarray(sample['actions'])[..., :6], last.astype(np.float32), st), limits)[:, 4] - begin)
        rows.append(dict(sample=sample, limits=limits, begin=begin, way=way, offset=np.nan, phase=moment))
kept.update(needed=np.array([x['way'][[a - 1 for a in AHEAD]] for x in rows]), most=np.array([np.abs(x['way']).max() for x in rows]), offset=np.array([x['offset'] for x in rows]), phase=np.array([x['phase'] for x in rows]), test=np.arange(len(rows)) < len(states))
print(len(rows), 'states,', int((kept['most'] >= 10).sum()), 'must turn 10 degrees or more;', {str(p): (int((kept['most'][kept['phase'] == p] < 10).sum()), int((kept['most'][kept['phase'] == p] >= 10).sum())) for p in np.unique(kept['phase'])}, flush=True)
JOINTS = out.with_name(out.stem + '-joints.npz')  # The whole arm after the same times, for hand_split.py.
arms = dict(np.load(JOINTS)) if JOINTS.exists() else {}
for name, where in (part.split('=') for part in [*sys.argv[2:], 's670=entity-sft-corrections-2-same-model/training']):
    if name in kept and name in arms:
        continue
    whole = np.zeros((len(rows), DRAWS, len(AHEAD), 6))
    policy, config, st = load_entity_checkpoint(ROOT / 'outputs' / where, 'mps')
    policy.eval()
    turns, jobs = np.zeros((len(rows), DRAWS, len(AHEAD))), [(i, d) for i in range(len(rows)) for d in range(DRAWS)]
    with isolated_evaluation(policy, 'mps'), torch.no_grad():
        for low in range(0, len(jobs), B):
            some = jobs[low:low + B]
            part = default_collate([rows[i]['sample'] for i, _ in some])
            part['images'] = part['images'].float().div_(255)
            chunks = supervised_batch_losses(policy, part, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=B, window_seeds=[(9000 + 100 * i + 1000003 * d) & 0x7fffffff for i, d in some], sample_actions=True).float().cpu().numpy()
            for (i, d), chunk in zip(some, chunks, strict=True):
                last = np.asarray(rows[i]['sample']['history_action'])[-1] * np.asarray(st['action_std']) + np.asarray(st['action_mean'])
                whole[i, d] = decode_joints(decode_actions(chunk, last.astype(np.float32), st), rows[i]['limits'])[[a - 1 for a in AHEAD]]
                turns[i, d] = np.degrees(whole[i, d, :, 4] - rows[i]['begin'])
    if name in kept:
        print(name, 'the turns come out again, largest difference in degrees', float(np.abs(kept[name] - turns).max().round(4)), flush=True)
    kept.setdefault(name, turns)
    arms[name] = whole
    np.savez(JOINTS, **arms)
    np.savez(out, **kept)
    print(time.strftime('%T'), name, 'done', flush=True)
    del policy
    torch.mps.empty_cache()
turned, test, late = kept['most'] >= 10, kept['test'], np.isin(kept['phase'], ['hovering', 'close and lift', 'late'])
for name in (k for k in kept if k not in ('needed', 'most', 'offset', 'phase', 'test')):
    for label, own in (('106: no turn needed', test & ~turned), ('106: 10 or more', test & turned), ('other: no turn needed', ~test & ~turned), ('other: 10 or more', ~test & turned),
                       ('other late: no turn', ~test & late & ~turned), ('other late: 10 or more', ~test & late & turned)):
        if own.sum() < 5:
            continue
        x, need = kept[name][own], kept['needed'][own]
        middle = x.mean(1)
        follows = [(middle[:, k] * need[:, k]).sum() / max((need[:, k] ** 2).sum(), 1e-9) for k in range(3)]
        print(f'{name:10} {label:22} n {own.sum():3} | spread', np.sqrt(x.var(1).mean(0)).round(1).tolist(), '| mean turn off by', np.abs(middle - need).mean(0).round(1).tolist(), '| part of the needed turn done', np.round(follows, 2).tolist() if 'more' in label else '-')
