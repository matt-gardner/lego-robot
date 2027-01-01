"""FORK from step 920 (262ce8a1, Jan 1 10:00Z): can the model learn the 155 taught answers of learn_check.py at all, if it sees nothing else and sees them ten times?
  arm A: the loop's present rate 4e-5;  arm B: three times that, 1.2e-4. Encoder a tenth, told distance 30 times, as in the loop. All else alike: start, order, moments, noise (one seed), the trainer's own losses, optimizer state and clipping.
A step: whole distance sets, the same moment and noise within a set, about 24 windows (as many as the loop gives to new answers, but here they are all there is: in the loop they are 24 of 119). A look: every answer once, about 6 steps.
Measured at 0, 3, 6 and 10 looks on the RAW weights, at 10 also on the mean (80 steps long, as in the loop: it hardly moves in so short a fork).
FIXED BEFOREHAND, RIGHT = within 6 mm and 12 degrees of the planner's closing:
  CAN LEARN     taught RIGHT >= 50% at 10 looks (raw)
  CARRIES OVER  untaught RIGHT gains >= 10 points against look 0, its 95% range over sets above 0
  BY HEART      can learn, and untaught gains under 5 points
  BRAKE         panel at the end: closes on time < .77 or turn share < .35
usage: fork_learn.py prepare | run A|B [OUT-NAME] | show    (Jan 1 10:25Z, after arm A: LOOKS=30 goes on and is asked at 20 and 30 too; the criteria stay those at 10 looks.)"""
import gc
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import torch

import byheart as b
import learn_check as L
import rl_sft

W, F = Path(__file__).parent, b.ROOT / 'outputs/loop-1-fork-390'
SAMPLES, STEP = W / 'fork-samples.pkl', int(os.environ.get('FORK_STEP', 920))
RATES = dict(A=4e-5, B=1.2e-4, D=4e-5)  # D (262ce8a1, 11:00Z): WINDOWS=155, all answers in every step, as calm as a step of the loop (119); noisy small steps or looks?
RATES.update(A30=RATES['A'], F=RATES['D'], S=RATES['D'])  # F and S: foretell.py.
LOOKS, WINDOWS = int(os.environ.get('LOOKS', 10)), int(os.environ.get('WINDOWS', 24))


def prepare():
    """The first four moments of every taught answer, as the loop draws them."""
    from so101.control_model.blind_grasps import first_good_frames
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches
    norm = json.loads((F / 'weights-880-mean/metadata.json').read_text())['normalization']
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer=rl_sft.RENDERER)
    provider.seen = Errors()

    def make(root, excluded=()):
        found = EntityTrajectoryDataset(root, 50, 4, 4, normalization=norm, excluded_sources=excluded, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
        found.target_mask, found.open_table, found.cut_pauses = True, 1., True
        return found
    made = CorrectionBatches(rl_sft.DATA / f'corrections/{L.NAME}/sft', make, seed=0, workers=2, renderer=rl_sft.RENDERER)
    made.bridge.ds.blind_grasps = first_good_frames([W / f'blind-{L.NAME}/corrections.json'])
    lines = {r['trajectory']: r['set'] for r in json.loads((W / f'{L.NAME}.json').read_text())}
    of, out = {}, []
    for key, (_, _, segment, _, _) in made.snapshot.data.items():
        of.setdefault(made.snapshot.view.report['recordings'][made.snapshot.segments[segment][0]['recording_id']]['trajectory'], []).append(key)
    jobs = [(t, i, key) for t, own in sorted(of.items()) for i, key in enumerate(sorted(own, key=lambda key: int(key.rsplit(':', 1)[1]))[:4])]
    for low in range(0, len(jobs), 32):
        for (t, i, _), packet in zip(jobs[low:low + 32], made.packets([key for *_, key in jobs[low:low + 32]])):
            out.append(dict(name=t, set=lines[t], moment=i, sample=packet['sample']))
    made.close()
    SAMPLES.write_bytes(pickle.dumps(out))
    print('READY', len(out), 'windows of', len(of), 'answers')


def run(arm, name=None):
    from torch.utils.data import default_collate
    from rl_mix import Mix
    from rl_sft import MaskTraining, Timed, attach_mask_head, load_entity_checkpoint, number, open_encoder, save_entity_checkpoint, say
    from so101.rollout_policy import NEEDED, BatchPolicy
    from so101.trajectory_data import decode_actions, decode_joints
    from wrist_side import beside, pose
    trainer, rate, out = rl_sft.trainer, RATES[arm], b.ROOT / f"outputs/{name or f'fork-{STEP}-{arm}'}"
    out.mkdir(parents=True, exist_ok=True)
    torch.mps.set_per_process_memory_fraction(number('GB', 24) * 1e9 / torch.mps.recommended_max_memory())
    torch.manual_seed(0), torch.mps.manual_seed(0)
    state, start = torch.load(F / f'state-{STEP}.pt', map_location='cpu', weights_only=False), 'c-1/weights-492-mean'
    policy, config, norm = loaded = load_entity_checkpoint(b.ROOT / 'outputs' / start, 'mps')
    policy.float().eval()
    from open_distance import open_distance
    config = open_distance(policy, config, norm)
    loaded = policy, config, norm
    m = policy.model
    m.box_to_base = .78
    for p in m.vlm_with_expert.get_vlm_model().parameters():
        p.requires_grad_(False)
    learns = {k: p for k, p in policy.named_parameters() if p.requires_grad}
    learns.update(open_encoder(policy, 12))
    import dataclasses
    config = dataclasses.replace(config, image_layers=m.open_image_layers)
    loaded = policy, config, norm
    m.rl_train_full_model = True
    attach_mask_head(policy, state['masks']['model'])
    masks = MaskTraining(policy, 2e-4, state['masks'])
    m.mask_to_base, m.mask_to_images = .5, .25
    assert learns.keys() == state['learned'].keys(), 'other tensors than the loop'
    with torch.no_grad():
        for k, v in state['learned'].items():
            learns[k].copy_(v.to(learns[k]))
    first = {id(p) for k, p in learns.items() if 'vision_model' in k or 'connector' in k}
    new = {id(p) for k, p in learns.items() if 'told_distance_proj' in k}
    lessons = torch.optim.AdamW([dict(params=[p for p in learns.values() if (id(p) in first) == own and id(p) not in new], lr=0.) for own in (False, True)] + [dict(params=[p for p in learns.values() if id(p) in new], lr=0.)], weight_decay=1e-10)
    lessons.load_state_dict(state['lessons'])
    for group, own in zip(lessons.param_groups, (rate, .1 * rate, 30. * rate)):
        group['lr'] = own
    mean = {k: state['mean'][k].to(p) for k, p in learns.items()}
    state = None
    gc.collect()
    import foretell
    rows, extra = list(L.states()), foretell.Extra(arm == 'S') if arm in ('F', 'S') else None
    policies = BatchPolicy(loaded, sizes=(8,))

    def ask(title):
        """RIGHT of every state, four plans each, as learn_check.ask."""
        found, began = [dict({k: v for k, v in r.items() if k in ('name', 'set', 'group', 'frame', 'row')}, plans=[]) for r in rows], time.time()
        for low in range(0, len(rows), 8):
            own = rows[low:low + 8]
            for n in range(4):
                with torch.no_grad():
                    chunks = policies.decide([{k: r['sample'][k] for k in NEEDED if k in r['sample']} for r in own], [n] * len(own))[0]
                for i, r in enumerate(own):
                    h = (np.asarray(r['sample']['history_action'])[-1] * np.asarray(norm['action_std']) + np.asarray(norm['action_mean'])).astype(np.float32)
                    plan = decode_joints(decode_actions(np.asarray(chunks[i], np.float32), h, norm), r['limits'])
                    k = int(b.closes(plan))
                    off = 1e3 * (np.asarray(b.p.hand(plan[min(k, 49)]), float) - r['hand'])
                    found[low + i]['plans'].append([k, float(off[2]), float(np.hypot(*off[:2])), float(beside(pose(plan[min(k, 49)]), r['pose']))])
        (out / f'asked-{title}.json').write_text(json.dumps(found))
        if arm in ('D', 'F', 'S'):
            foretell.measure(policies, out / f'foretold-{title}.pkl')
        right = {g: np.mean([np.mean([RIGHT(p) for p in r['plans']]) for r in found if r['group'] == g and r['row'] < 48]) for g in ('taught', 'untaught')}
        say(f'{arm} {title}: RIGHT taught {right["taught"]:.1%}, untaught {right["untaught"]:.1%} ({time.time() - began:.0f} s)')

    def with_mean(do):
        kept = {k: p.detach().clone() for k, p in learns.items()}
        with torch.no_grad():
            for k, p in learns.items():
                p.copy_(mean[k])
            try:
                return do()
            finally:
                for k, p in learns.items():
                    p.copy_(kept[k])

    sets, of = {}, {(r['name'], r['moment']): r['sample'] for r in pickle.loads(SAMPLES.read_bytes())}
    for r in sorted({(r['set'], r['name']) for r in pickle.loads(SAMPLES.read_bytes())}):
        sets.setdefault(r[0], []).append(r[1])
    rng, log, step, seen = np.random.default_rng(0), (out / 'log.jsonl').open('a'), 0, 0
    say(f'FORK {arm} from step {STEP}: rate {rate:g}, {len(sets)} sets, {sum(map(len, sets.values()))} answers, {len(rows)} states to ask')
    if arm == 'S':  # The same start, seeds and states as F: its look 0 is F's (the loop waits, 12:45Z).
        import shutil
        for name in ('asked-0.json', 'foretold-0.pkl'):
            shutil.copy(b.ROOT / f'outputs/fork-{STEP}-F' / name, out / name)
    else:
        ask('0')
    for look in range(1, LOOKS + 1):
        order, batches = [sorted(sets)[i] for i in rng.permutation(len(sets))], [[]]
        for line in order:
            if sum(len(sets[x]) for x in batches[-1]) >= WINDOWS:
                batches.append([])
            batches[-1].append(line)
        for lines in batches:
            began, windows = time.time(), []
            for i, line in enumerate(lines):
                at = int(rng.integers(4))
                for t in sets[line]:
                    moment = max(k for k in range(at + 1) if (t, k) in of)
                    windows.append((i, of[t, moment]))
            batch = default_collate([s for _, s in windows])
            batch['images'] = batch['images'].float().div_(255)
            same = [i for i, _ in windows]
            batch['noise_of'] = torch.tensor([same.index(i) for i in same])
            lessons.zero_grad(set_to_none=True), masks.zero_grad()
            losses = trainer.supervised_batch_losses(policy, batch, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=4, accumulate_gradients=True, loss_scale=1., depth=(.02, .8, 1., 1.))[0]
            told = extra.loss(trainer, policy, config) if extra else {}
            sizes = [float(torch.nn.utils.clip_grad_norm_(own, 10.)) for own in ([p for p in learns.values() if id(p) not in new and id(p) not in first], [p for p in learns.values() if id(p) in first], [p for p in learns.values() if id(p) in new])]
            if not np.isfinite(sum(sizes)):
                raise FloatingPointError('the gradient of a lesson is not finite')
            lessons.step(), masks.step()
            step, seen = step + 1, seen + len(windows)
            with torch.no_grad():
                for k, p in learns.items():
                    mean[k].lerp_(p.detach(), 1 / 80)
            row = dict(step=step, look=look, windows=len(windows), seconds=round(time.time() - began, 1), gradient=sizes, **{k: round(float(v), 4) for k, v in losses.items() if k.endswith('loss')}, **{f'foretold {k}': round(float(told[k]), 4) for k in ('box_loss', 'depth_loss') if k in told})
            log.write(json.dumps(row) + '\n'), log.flush()
        say(f"{arm} look {look}, step {step}, {seen} windows, action loss {row['action_loss']}, {row['seconds']} s a step, graphics {torch.mps.driver_allocated_memory() / 1e9:.1f} GB")
        if look in (3, 6, 10, 20, 30, 45, 60) and (WINDOWS < 100 or look in (10, 30, 60)):
            torch.mps.empty_cache()
            ask(str(look))
        if (look == 10 or look == LOOKS) and arm != 'S':
            with_mean(lambda: ask(f'{look}-mean'))
    mix, learning = Mix(norm, 0, 0), Timed(loaded, sizes=(8, 12, 16, 24, 32))
    found = dict(raw=mix.panel(learning.decide), mean=with_mean(lambda: mix.panel(learning.decide)))
    (out / 'panel.json').write_text(json.dumps(found))
    say(arm, 'PANEL', {k: {x: v[x] for x in ('closes_on_time', 'closes_too_early', 'turn_share')} for k, v in found.items()})
    source = json.loads((b.ROOT / 'outputs' / start / 'metadata.json').read_text())['source_checkpoint']
    save_entity_checkpoint(out / 'weights-raw', policy, config, source, norm, exist_ok=True)
    say(f'FORK {arm} OVER')


RIGHT = lambda p: np.hypot(p[1], p[2]) <= 6 and p[3] <= 12 and p[0] < 50


def show():
    rng = np.random.default_rng(0)
    for arm in RATES:
        out = b.ROOT / f'outputs/fork-{STEP}-{arm}'
        if not (out / 'asked-0.json').exists():
            continue
        base = [r for r in json.loads((out / 'asked-0.json').read_text()) if r['row'] < 48]
        for title in ('0', '3', '6', '10', '10-mean', '20', '30', '30-mean', '60', '60-mean'):
            file = out / f'asked-{title}.json'
            if not file.exists():
                continue
            now, line = [r for r in json.loads(file.read_text()) if r['row'] < 48], []
            for g in ('taught', 'untaught'):
                k = [i for i, r in enumerate(now) if r['group'] == g]
                v, z = (np.array([np.mean([RIGHT(p) for p in rows[i]['plans']]) for i in k]) for rows in (now, base))
                s = np.array([now[i]['set'] for i in k])
                own = [np.flatnonzero(s == x) for x in sorted(set(s))]
                many = [(v - z)[np.concatenate([own[i] for i in rng.integers(len(own), size=len(own))])].mean() for _ in range(2000)]
                p = np.array([x for i in k for x in now[i]['plans'] if x[0] < 50])
                near = np.mean([np.mean([np.hypot(x[1], x[2]) <= 10 and x[3] <= 20 and x[0] < 50 for x in now[i]['plans']]) for i in k])
                time_ = np.mean([np.mean([abs(x[0] - now[i]['row']) <= 5 for x in now[i]['plans']]) for i in k])
                line.append(f'{g} RIGHT {v.mean():.0%} (gain {(v - z).mean():+.0%}, {np.percentile(many, 2.5):+.0%} to {np.percentile(many, 97.5):+.0%}), 10 mm/20 deg {near:.0%}, in time {time_:.0%}, height {np.median(np.abs(p[:, 1])):.1f} beside {np.median(p[:, 2]):.1f} mm turn {np.median(p[:, 3]):.0f}')
            print(f'{arm} look {title:8}', ' | '.join(line))
        if (out / 'panel.json').exists():
            print(arm, 'panel', {k: {x: v[x] for x in ('closes_on_time', 'closes_too_early', 'turn_share')} for k, v in json.loads((out / 'panel.json').read_text()).items()})


if __name__ == '__main__':
    dict(prepare=prepare, run=lambda: run(*sys.argv[2:]), show=show)[sys.argv[1]]()
