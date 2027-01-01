"""By-heart test (coordinator, Dec 31 14:2xZ): can this model learn the hovering states at all? A diagnosis, its weights are thrown away.
Moments: grasp corrections of round-rl50 that begin with the hand standing open at the piece, where the planner first moves the hand a little and then closes.
 taught: those made from hovers of ways-a/-b/-c (rl-loop-stand-*) and others like them; apart: the same kind on other piles, not in the test's lessons (the night runs had them too, as they had the taught ones);
 new: rl-loop-stand-rest-n3, never taught to any model. No pile in two groups.
usage: byheart.py lists | prepare | planner | panel NAME=WEIGHTS ... | train OUT WEIGHTS      env RATE=5e-5 IMAGE_PART=.1 STEPS=150 EVERY=25"""
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

os.environ.setdefault('CODE', os.environ['CODES'] + '/code-closing')
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src', os.environ['CODES'] + '/code-closing/scripts']
import numpy as np

import push_panel as p

W, ROOT, P = p.W, p.ROOT, Path(os.environ['LEGO_PLANNER'])
SET, LISTS, FILE, GROUPS = ROOT / 'data/corrections/round-rl50', W / 'byheart.json', W / 'byheart-panel.pkl', ('taught', 'apart', 'new', 'guard')
N3 = P / 'other-commands/rl-loop-stand-rest-n3/before-lift/trajectories'
SHUT = .1  # The jaws are told to close by this much: the closing begins.


def rows_of(t, frame):
    """The planner's next 50 targets, 30 a second."""
    told, tick = np.asarray(t['requested_joint_targets_rad'], float), t.observation_ticks[frame]
    return told[np.minimum(np.round(tick + np.arange(50) / 30 / .002).astype(int), len(told) - 1)]


def closes(plan):
    shut = np.flatnonzero(plan[:, 5] < plan[0, 5] - SHUT)
    return int(shut[0]) if len(shut) else 50


def change(plan, row):
    """How the hand moves from the plan's beginning to ``row``, seen from the hand: mm along its three axes, degrees about them."""
    p.hand(plan[0])
    (a, x), (b, y) = (p.robot.frames(plan[i])[4] for i in (0, min(row, 49)))
    a, b, x, y = p.hand(plan[0]), p.hand(plan[min(row, 49)]), np.asarray(x), np.asarray(y)
    turn = x.T @ y
    angle = np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1))
    axis = np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]]) / max(2 * np.sin(angle), 1e-9)
    return np.r_[1000 * x.T @ (b - a), np.degrees(angle) * axis]


def lists():
    from so101.control_model.rolling_resident import Snapshot
    from so101.trajectory_data import load_trajectory

    s, stand = Snapshot(SET / 'sft'), json.loads((W / 'stand-keys.json').read_text())
    assert stand['set'] == 'round-rl50'
    R, C, windows = s.view.report['recordings'], s.view.report['corrections'], {}
    for key, (_, _, segment, _, _) in s.data.items():
        rid = s.segments[segment][0]['recording_id']
        if rid in C and R[rid]['command'] == 'grasp':
            windows.setdefault(rid, []).append((int(key.rsplit(':', 1)[1]), key))
    stands = {k for own in (*stand['now']['grasp'].values(), *stand['move'].values(), stand['later']) for k in own}
    found, seen = {}, set()
    for rid, own in windows.items():
        own.sort()
        if own[0][1] not in stands and rid not in stand['hover']:
            continue
        t = load_trajectory(SET / 'trajectories' / R[rid]['trajectory'])
        plan = rows_of(t, own[0][0])
        row = closes(plan)
        need = change(plan, row)
        if rid not in stand['hover'] and (row >= 50 or np.linalg.norm(need[:3]) < 4 and np.linalg.norm(need[3:]) < 5 or np.linalg.norm(need[:3]) > 40):
            continue
        state = C[rid].get('attempt'), own[0][0]
        if state in seen:  # One answer a state, so that the panel's right answer is the only one taught.
            continue
        seen.add(state)
        found[rid] = dict(trajectory=R[rid]['trajectory'], frame=own[0][0], closes=row, need=need.round(1).tolist(), keys=[k for f, k in own if f <= own[0][0] + min(row, 50) + 15])
    fresh = []
    use = {line.strip() for line in (P / 'results/rl-loop-stand-rest-n3/use.txt').read_text().splitlines() if line.strip()}
    for folder in sorted(N3.glob('pile_*/traj_*')):
        t = load_trajectory(folder)
        if t.doc['recording_id'] in use:
            fresh.append(folder)
    rng, piles = np.random.default_rng(311), lambda rid: found[rid]['trajectory'].split('/')[0]
    core = [rid for rid in found if rid in stand['hover'] and piles(rid) not in {f.parent.name for f in fresh}]  # The few new ones all stay new.
    mine = {piles(rid) for rid in core}
    new = [f for f in fresh if f.parent.name not in mine]
    others = [rid for rid in found if rid not in core and piles(rid) not in {f.parent.name for f in new}]
    order = [sorted({piles(rid) for rid in others})[i] for i in rng.permutation(len({piles(rid) for rid in others}))]
    free = [x for x in order if x not in mine]
    apart_piles, count = set(), 0
    for pile in free:
        if count < 80:
            apart_piles.add(pile)
            count += sum(piles(rid) == pile for rid in others)
    apart = [rid for rid in others if piles(rid) in apart_piles]
    rest = [rid for rid in others if piles(rid) not in apart_piles]
    taught = core + [rest[i] for i in rng.permutation(len(rest))[:max(0, 100 - len(core))]]
    out = dict(taught={r: found[r] for r in taught}, apart={r: found[r] for r in apart}, new=[str(f) for f in new], new_on_taught_piles=[str(f) for f in fresh if f not in new])
    if 'ALL' in os.environ:  # Second leg: every moment of the kind but the ones apart and those on the piles of the new ones. The panel stays the same.
        before = json.loads(LISTS.read_text())
        never = {v['trajectory'].split('/')[0] for v in before['apart'].values()} | {f.parent.name for f in new}
        many = {rid: v for rid, v in found.items() if v['trajectory'].split('/')[0] not in never}
        assert before['taught'].keys() <= many.keys() and not before['apart'].keys() & many.keys()
        (W / 'byheart-all.json').write_text(json.dumps(dict(taught=many)))
        p.say('ALL', len(many), 'moments on', len({v['trajectory'].split('/')[0] for v in many.values()}), 'piles, windows', sum(len(v['keys']) for v in many.values()))
        return
    LISTS.write_text(json.dumps(out))
    p.say('moments of the kind', len(found), '| taught', len(taught), 'of them from hovers of the ways', len(core), '| apart', len(apart), '| new', len(new), 'of', len(fresh), '| windows taught', sum(len(found[r]['keys']) for r in taught))


def prepare(*more):
    """``more``: a kind and folders of trajectories, for a file of their own."""
    from so101.control_model.live_policy import LivePolicy  # noqa: F401
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.control_model.seen_command import JAW, Belief, Errors
    from so101.control_model.seen_scene import believe, wrist_rig
    from so101.corrections import decision_frame
    from so101.rollout_policy import World
    from so101.trajectory_data import load_trajectory

    told_, weights = json.loads(LISTS.read_text()), ROOT / 'outputs/night-3/weights-3280-mean'
    config, norm, rig, rows = EntityModelConfig(**json.loads((weights / 'entity_config.json').read_text())), json.loads((weights / 'metadata.json').read_text())['normalization'], wrist_rig(), []
    jobs = [(g, SET / 'trajectories' / v['trajectory'], v['frame']) for g in GROUPS[:2] for v in told_[g].values()] + [('new', Path(f), None) for f in told_['new']]
    file = FILE
    if more:
        file, taught_piles = W / f"{'mine' if more[0] == 'mine' else 'byheart-panel'}-{more[0]}-{Path(more[1]).parent.parent.name}.pkl", {v['trajectory'].split('/')[0] for v in json.loads((W / 'byheart-all.json').read_text())['taught'].values()}
        jobs = []
        for place in more[1:]:
            name = Path(place).parent.parent.name
            lines = next((f for f in (Path(place).parent.parent / 'panel.txt', P / f'results/{name}/use.txt', Path(place).parent / 'use.txt') if f.exists()), None)
            use = lines and {line.strip().split('/')[-1] for line in lines.read_text().splitlines() if line.strip()}
            for f in sorted(Path(place).glob('pile_*/traj_*')):
                if use is None or f.name in use or load_trajectory(f).doc['recording_id'] in use:
                    jobs.append((more[0], f, None))
        jobs = [j for j in jobs if more[0] != 'new' or j[1].parent.name not in taught_piles]
        p.say(len(jobs), 'recordings,', sum(f.parent.name in taught_piles for _, f, _ in jobs), 'on piles of the lessons')
    for group, folder, frame in jobs:
        t = load_trajectory(folder)
        frame = decision_frame(t) if frame is None else frame
        frame = max(frame, 3)
        bodies, joints, applied, own = np.asarray(t['body_poses_xyz_wxyz']), np.asarray(t['joint_positions_rad']), np.asarray(t['applied_joint_targets_rad']), t.command['target_index']
        links, ticks, limits = np.asarray(t['arm_poses_xyz_wxyz']).reshape(len(bodies), -1, 7), np.asarray(t.observation_ticks), np.asarray(t.joint_limits)
        told = np.where((ticks > 0)[:, None], applied[np.maximum(ticks, 1) - 1], joints)
        belief = believe(Belief(float(limits[JAW, 0]), Errors()), bodies[:frame + 1, own], links[:frame + 1, rig['link']], rig, joints[:frame + 1, JAW], told[:frame + 1, JAW])
        sample = World(folder, config, norm, {'samples': 256}, Errors()).look(frame, 0, joints[frame - 3:frame + 1], told[frame - 3:frame + 1], links[:frame + 1], bodies[:frame + 1], belief, f'0:{folder.name}')
        rows.append(dict(kind=group, id=f'{folder.parent.name}/{folder.name}', frame=int(frame), sample=sample, limits=limits, planner=rows_of(t, frame)))
        if len(rows) % 40 == 0:
            p.say(len(rows), 'of', len(jobs))
    file.with_suffix('.part').write_bytes(pickle.dumps(rows))
    file.with_suffix('.part').replace(file)
    p.say('BY-HEART PANEL READY', {g: sum(r['kind'] == g for r in rows) for g in GROUPS})


def summary(rows, plans):
    out = {}
    for group in GROUPS:
        need, does, when = [], [], []
        for row, some in zip(rows, plans):
            if row['kind'] == group:
                right = closes(row['planner'])
                for plan in some:
                    need.append(change(row['planner'], right))
                    does.append(change(plan, right))  # At the moment at which the planner begins to close.
                    when.append((right, closes(plan)))
        if not need:
            continue
        need, does, when = np.array(need), np.array(does), np.array(when)
        known = when[:, 0] < 50
        both = lambda some: dict(together=round(float(np.corrcoef(need[:, some].ravel(), does[:, some].ravel())[0, 1]), 2) if does[:, some].std() > 1e-9 else None, share_of_it=round(float((need[:, some] * does[:, some]).sum() / (need[:, some] ** 2).sum()), 2),
                                 off=round(float(np.median(np.linalg.norm(need[:, some] - does[:, some], axis=1))), 1), needed=round(float(np.median(np.linalg.norm(need[:, some], axis=1))), 1))
        out[group] = dict(closes_within_half_a_second=round(float((np.abs(when[known, 0] - when[known, 1]) <= 15).mean()), 3), never_closes=round(float((when[known, 1] >= 50).mean()), 3), too_early=round(float((when[:, 1] < when[:, 0] - 15).mean()), 3),
                          shift_mm=both([0, 1, 2]), turn_deg=both([3, 4, 5]), of=len(need))
    return out


def panel(decide, s):
    from so101.trajectory_data import decode_actions, decode_joints
    rows, plans = [r for f in sorted(W.glob('byheart-panel*.pkl')) for r in pickle.loads(f.read_bytes())], []
    for low in range(0, len(rows), 16):
        some, both = rows[low:low + 16], []
        for d in range(2):
            chunks = decide([dict(r['sample']) for r in some], [int(hashlib.sha256(f"{r['id']}/{d}".encode()).hexdigest()[:7], 16) for r in some])[0]
            both.append([decode_joints(decode_actions(np.asarray(c, np.float32), (np.asarray(r['sample']['history_action'])[-1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])).astype(np.float32), s), r['limits']) for r, c in zip(some, chunks)])
        plans += list(zip(*both))
    return summary(rows, plans)


def train(out, weights):
    import dataclasses
    from types import SimpleNamespace

    import torch
    from rl_sft import DATA, RENDERER, Errors, MaskTraining, Timed, attach_mask_head, load_entity_checkpoint, open_encoder, save_entity_checkpoint, trainer  # noqa: F401
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint, save_entity_checkpoint
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches

    out.mkdir(parents=True, exist_ok=True)
    number = lambda name, usual: type(usual)(os.environ.get(name, usual))
    rate, steps, every, taught = number('RATE', 5e-5), number('STEPS', 150), number('EVERY', 25), json.loads(Path(os.environ.get('LESSONS', LISTS)).read_text())['taught']
    torch.mps.set_per_process_memory_fraction(number('GB', 34) * 1e9 / torch.mps.recommended_max_memory())
    policy, config, normalization = loaded = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
    policy.float().eval()
    policy.model.box_to_base = .78
    for q in policy.model.vlm_with_expert.get_vlm_model().parameters():
        q.requires_grad_(False)
    learns = {key: q for key, q in policy.named_parameters() if q.requires_grad}
    learns.update(open_encoder(policy, number('IMAGE_LAYERS', 12)))
    config = dataclasses.replace(config, image_layers=policy.model.open_image_layers)
    policy.model.rl_train_full_model = True
    attach_mask_head(policy, torch.load(ROOT / 'outputs' / weights / 'mask_head.pt', map_location='cpu', weights_only=True))
    masks = MaskTraining(policy, 2e-4, None)
    policy.model.mask_to_base, policy.model.mask_to_images = .5, .25
    image = {id(q) for key, q in learns.items() if 'vision_model' in key or 'connector' in key}
    optimizer = torch.optim.AdamW([dict(params=[q for q in learns.values() if (id(q) in image) == own], lr=0.) for own in (False, True)], weight_decay=1e-10)
    learning = Timed(loaded, sizes=(16,))

    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer=RENDERER)
    provider.seen = Errors()

    def make(root, excluded=()):
        found = EntityTrajectoryDataset(root, 50, 4, 4, normalization=normalization, excluded_sources=excluded, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
        found.target_mask, found.blind_grasps, found.untaught_moments, found.open_table = True, {}, {}, 0.
        return found
    batches = CorrectionBatches(SET / 'sft', make, seed=5, at_decision=.5, groups=0, newest=0., workers=number('CORRECTION_WORKERS', 3), renderer=RENDERER, restart_bytes=int(9e9))
    rng, moments = np.random.default_rng(5), list(taught.values())

    def draw(count):
        """Each moment about as often: half of the windows from its first 0.4 s, where the hand still stands, half from there to just after the closing."""
        found = []
        while len(found) < count:
            draw.order = draw.order or list(rng.permutation(len(moments)))
            keys = moments[draw.order.pop()]['keys']
            some = keys[:12] if len(found) % 2 == 0 or len(keys) <= 12 else keys[12:]
            found.append(some[rng.integers(len(some))])
        return found
    draw.order = []
    batches.windows.draw = draw

    log = out / 'log.jsonl'

    def look(step, errors):
        with torch.no_grad():
            row = dict(step=step, at=time.strftime('%T'), **{k: round(float(np.mean([e[k] for e in errors])), 4) for k in (errors[0] if errors else {})}, **panel(learning.decide, normalization))
        with log.open('a') as f:
            f.write(json.dumps(row) + '\n')
        p.say(json.dumps(row))
        torch.mps.empty_cache()
    try:
        look(0, [])
        errors = []
        for step in range(1, steps + 1):
            for group, part in zip(optimizer.param_groups, (1., number('IMAGE_PART', .1))):
                group['lr'] = rate * part * min(1., step / 10)
            optimizer.zero_grad(set_to_none=True)
            masks.zero_grad()
            batch = batches.batch(32)
            batch = {k: v.to('mps') if hasattr(v, 'to') and k == 'images' else v for k, v in batch.items()}
            losses = trainer.supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=8, accumulate_gradients=True, loss_scale=1., depth=(.02, .8, 1., 1.))[0]
            for own in (True, False):
                size = float(torch.nn.utils.clip_grad_norm_([q for q in learns.values() if (id(q) in image) == own], 10.))
                if not np.isfinite(size):
                    raise FloatingPointError('the gradient is not finite')
            optimizer.step()
            masks.step()
            errors.append({k[:-5]: float(losses[k]) for k in ('action_loss', 'mask_loss', 'box_loss') if k in losses})
            if torch.mps.driver_allocated_memory() > 12e9:
                torch.mps.empty_cache()
            if step in (1, 5, 10):
                p.say('step', step, errors[-1])
            if step % every == 0:
                optimizer.zero_grad(set_to_none=True)
                look(step, errors)
                errors = []
            if (W / 'THERMAL-STOP').exists() or (out / 'STOP').exists():
                break
        source = json.loads((ROOT / 'outputs' / weights / 'metadata.json').read_text())['source_checkpoint']
        save_entity_checkpoint(out / 'weights', policy, config, source, normalization, exist_ok=True)
        p.say('BY-HEART OVER after step', step)
    finally:
        batches.close()


if __name__ == '__main__':
    if sys.argv[1] == 'lists':
        lists()
    elif sys.argv[1] == 'prepare':
        prepare(*sys.argv[2:])
    elif sys.argv[1] == 'planner':
        rows = pickle.loads(FILE.read_bytes())
        p.say('planner', json.dumps(summary(rows, [[r['planner']] for r in rows])))
    elif sys.argv[1] == 'train':
        train(ROOT / 'outputs' / sys.argv[2], sys.argv[3])
    else:
        import torch
        from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
        from so101.rollout_policy import BatchPolicy
        for word in sys.argv[2:]:
            name, weights = word.split('=')
            loaded = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
            loaded[0].float().eval()
            with torch.no_grad():
                p.say(name, json.dumps(panel(BatchPolicy(loaded, sizes=(16,)).decide, loaded[2])))
            del loaded
            torch.mps.empty_cache()
