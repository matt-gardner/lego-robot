"""THE CONTINUOUS LOOP (Matt, Dec 31): lessons.py, whose lessons take in new answers while they run (loop_fresh.py), and after every LOOP_STEPS steps a round of fresh plays with the running mean (loop_play.py; LOOP_SERVER, ENGINE_SHA256, RECORDINGS). Below, what lessons.py says of itself.

The lessons of rl_sft.py alone: the same live mix, losses, rates, optimizer and running mean, but no play and no RL step (coordinator, Dec 30 00:45Z).

Answers whether the lessons keep the whole grasps, and is at the same time the next round of learning from corrections.
usage: lessons.py OUT     continues from OUT/state.pt; OUT/STOP ends it after the step and saves.
Environment as in rl-options.sh: WEIGHTS, HEAD, CORRECTIONS, SEED, MEAN_STEPS, RENDERER_BYTES ...; STEPS=500, FIRST=120 (steps at FIRST_RATE=1e-5 and a third of it for the encoder, then half), KEEP='60 120 180 300 400 500'."""
import dataclasses
import gc
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from loop_fresh import Fresh
from loop_play import Plays
from rl_sft import ROOT, DATA, W, MaskTraining, Sft, Timed, attach_mask_head, load_entity_checkpoint, number, open_encoder, save_entity_checkpoint, say


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    state_file, weights, log = out / 'state.pt', os.environ['WEIGHTS'], out / 'log.jsonl'
    state = torch.load(state_file, map_location='cpu', weights_only=False) if state_file.exists() else None
    torch.mps.set_per_process_memory_fraction(number('GB', 36) * 1e9 / torch.mps.recommended_max_memory())
    policy, config, normalization = loaded = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
    policy.float().eval()
    if number('DISTANCE', 0):  # Matt, Dec 30: the approximate distance piece - goal, see told_distance.py.
        from open_distance import open_distance
        config = open_distance(policy, config, normalization)
        loaded = policy, config, normalization
    assert not number('DISTANCE', 0) or config.told_distance is not None
    policy.model.box_to_base = .78
    for p in policy.model.vlm_with_expert.get_vlm_model().parameters():
        p.requires_grad_(False)
    learns = {key: p for key, p in policy.named_parameters() if p.requires_grad}
    learns.update(open_encoder(policy, number('IMAGE_LAYERS', 4)))
    config = dataclasses.replace(config, image_layers=policy.model.open_image_layers)  # What is saved says how much is open.
    say(len(learns), 'tensors learn,', sum(p.numel() for p in learns.values()), 'numbers, from', weights)
    policy.model.rl_train_full_model = True
    attach_mask_head(policy, torch.load(ROOT / 'outputs' / os.environ['HEAD'], map_location='cpu', weights_only=True) if not state else state['masks']['model'])
    masks = MaskTraining(policy, 2e-4, state and state['masks'])
    policy.model.mask_to_base, policy.model.mask_to_images = number('MASK_TO_BASE', .5), number('MASK_TO_IMAGES', .25)
    if state:
        with torch.no_grad():
            for key, value in state['learned'].items():
                learns[key].copy_(value.to(learns[key]))
    step, until, keep = state['step'] if state else 0, number('STEPS', 500), set(map(int, os.environ.get('KEEP', '60 120 180 300 400 500').split()))
    sft = Sft(policy, config, normalization, masks, DATA / os.environ.get('ORDINARY_SET', 'sft-audited-20261226'), os.environ['CORRECTIONS'], number('SEED', 1) + step // 20)
    learning = Timed(loaded, sizes=(8, 12, 16, 24, 32))  # For the panel.
    fresh = Fresh(sft, out, say)
    fresh.step = step

    first = {id(p) for key, p in learns.items() if 'vision_model' in key or 'connector' in key}
    new = {id(p) for key, p in learns.items() if 'told_distance_proj' in key}  # Starts at zero: at the usual rate it would hardly move.
    lessons = torch.optim.AdamW([dict(params=[p for p in learns.values() if (id(p) in first) == own and id(p) not in new], lr=0.) for own in (False, True) if own is False or first] + ([dict(params=[p for p in learns.values() if id(p) in new], lr=0.)] if new else []), weight_decay=1e-10)
    assert not new or first, 'the rates are given by place'
    if state:
        lessons.load_state_dict(state['lessons'])
    elif os.environ.get('LESSONS_FROM'):  # A fresh optimizer steps by the full rate at first; that of the run before goes on calmly.
        lessons.load_state_dict(torch.load(ROOT / 'outputs' / os.environ['LESSONS_FROM'], map_location='cpu', weights_only=False)['lessons'])
    mean = {key: (state['mean'][key].to(p) if state else p.detach().clone()) for key, p in learns.items()}
    state = None
    gc.collect()
    steady = bool(number('STEADY', 0)) and bool(os.environ.get('LOOP_SERVER'))  # Plays beside the lessons without rounds (Matt, Dec 31): loop_steady.py.
    if steady:
        from loop_steady import Steady
        plays = Steady(loaded, learns, mean, out, ROOT / 'data/collection-logs/episode-tests' / os.environ['LOOP_SERVER'], os.environ['ENGINE_SHA256'], say, weights)
        plays.step, sft.between = step, plays.pump
    else:
        plays = Plays(loaded, learns, mean, out, ROOT / 'data/collection-logs/episode-tests' / os.environ['LOOP_SERVER'], os.environ['ENGINE_SHA256'], say) if os.environ.get('LOOP_SERVER') else None
    played_at = step

    def panels():
        """Of the learned weights and of their running mean."""
        with torch.no_grad():
            found, learned = dict(panel=sft.mix.panel(learning.decide)), {key: p.detach().clone() for key, p in learns.items()}
            try:
                for key, p in learns.items():
                    p.copy_(mean[key])
                found['panel_mean'] = sft.mix.panel(learning.decide)
            finally:
                for key, p in learns.items():
                    p.copy_(learned[key])
        torch.mps.empty_cache()
        return found

    # The night run (UNTIL, seconds since 1970): warm-up, PEAK for HOLD of the time, then smoothly down to LAST; begun once, so a restart goes on in the same course.
    until_time, course = number('UNTIL', 0.), out / 'began.json'
    if until_time and not course.exists():
        course.write_text(json.dumps(dict(began=time.time(), step=step)))
    began_all = json.loads(course.read_text()) if until_time else None

    def rates():
        """For everything but the encoder, and for the encoder's last layers with the connector."""
        if not until_time:
            rate = number('FIRST_RATE', 1e-5) * (1. if step < number('FIRST', 120) else .5)
            return rate, number('ENCODER_PART', .3) * rate
        peak, last, hold = number('PEAK', 3e-5), number('LAST', 5e-6), number('HOLD', .4)
        share = min(1., (time.time() - began_all['began']) / (until_time - began_all['began']))
        rate = peak if share < hold else last + (peak - last) * .5 * (1 + np.cos(np.pi * (share - hold) / (1 - hold)))
        rate = float(rate * min(1., (step - began_all['step'] + 1) / 100))
        if os.environ.get('FALL'):  # 'FROM:STEPS:LAST' (262ce8a1, Jan 1 14:20Z): from that step on the rate falls as a cosine from PEAK to LAST within so many steps and stays there.
            start, over, low = (float(x) for x in os.environ['FALL'].split(':'))
            rate = low + (peak - low) * .5 * (1 + float(np.cos(np.pi * min(1., max(0., step - start) / over))))
        return rate, number('ENCODER_PART', .1) * rate

    def save(name):
        learned = {key: p.detach().cpu().clone() for key, p in learns.items()}
        torch.save(dict(step=step, learned=learned, mean={key: value.cpu() for key, value in mean.items()}, masks=masks.state(), lessons=lessons.state_dict(), start=weights), out / 'state.part')
        if name and state_file.exists():  # The kept save before this one: the guard goes back to it.
            (out / 'state-previous.pt').unlink(missing_ok=True)
            os.link(state_file, out / 'state-previous.pt')
        (out / 'state.part').replace(state_file)
        if name:
            source = json.loads((ROOT / 'outputs' / weights / 'metadata.json').read_text())['source_checkpoint']
            save_entity_checkpoint(out / name, policy, config, source, normalization, exist_ok=True)
            with torch.no_grad():
                for key, p in learns.items():
                    p.copy_(mean[key])
                try:
                    save_entity_checkpoint(out / f'{name}-mean', policy, config, source, normalization, exist_ok=True)
                finally:
                    for key, p in learns.items():
                        p.copy_(learned[key].to(p))

    try:
        found, began, saved_at, low_before = [], time.time(), time.time(), False
        while (time.time() < until_time if until_time else step < until) and not (W / 'THERMAL-STOP').exists():
            rate, encoder_rate = rates()
            for group, own in zip(lessons.param_groups, (rate, encoder_rate, number('NEW_PART', 30.) * rate)):
                group['lr'] = own
            lessons.zero_grad(set_to_none=True)
            sft.loss()
            size = float(torch.nn.utils.clip_grad_norm_([p for p in learns.values() if id(p) not in new and id(p) not in first], 10.))
            image_size = float(torch.nn.utils.clip_grad_norm_([p for p in learns.values() if id(p) in first], 10.)) if first else 0.  # By itself since night-3: with 12 layers open it is four times that of 4, and cut the steps of all others.
            new_size = float(torch.nn.utils.clip_grad_norm_([p for p in learns.values() if id(p) in new], 10.)) if new else 0.
            if not np.isfinite(size + image_size + new_size):
                raise FloatingPointError('the gradient of a lesson is not finite')
            lessons.step()
            step += 1
            fresh.step = step
            if plays:
                plays.step = step
                plays.tend()
            with torch.no_grad():
                for key, p in learns.items():
                    mean[key].lerp_(p.detach(), 1 / number('MEAN_STEPS', 105))
            found.append(dict(sft.last, gradient=size, **{'gradient of image parts': image_size}, **({'gradient of new weights': new_size, 'new weights, spread': float(next(p for p in learns.values() if id(p) in new).detach().std())} if new else {})))
            if torch.mps.driver_allocated_memory() > number('LESSON_CACHE', 14e9):  # Batches of other sizes leave their buffers behind.
                torch.mps.empty_cache()
            stop = (out / 'STOP').exists()
            due = until_time and (time.time() - saved_at > number('SAVE_EVERY', 3600) or time.time() >= until_time)  # At night by the clock, not by the step.
            last = bool(until_time) and time.time() >= until_time or not until_time and step == until
            if step % 20 and step not in keep and not last and not stop and not due:
                continue
            lessons.zero_grad(set_to_none=True)
            drawn = max(1, sft.mix.tally.pop('steps', 1))
            row = dict(step=step, at=time.strftime('%H:%M:%S'), took_s=round(time.time() - began, 1), rate=rate, **{key: round(float(np.mean([r[key] for r in found if key in r])), 4) for key in sorted(set().union(*found))},
                       drawn_a_step={key: round(value / drawn, 2) for key, value in sorted(sft.mix.tally.items())}, one_own_correction_drawn_at_most=max(sft.drawn_most.values(), default=0))
            sft.mix.tally.clear()
            low_now = None
            if (not until_time and not step % 60) or step in keep or stop or due or last:
                row.update(panels())
                low_now = row['panel_mean']['closes_on_time'] < number('LEAST_CLOSING', .74) or row['panel_mean']['turn_share'] < number('LEAST_TURN', .30)
                if until_time and low_now and low_before:  # Before saving: state.pt stays the last one.
                    (out / 'HELD').write_text(json.dumps(row['panel_mean']))
                    say('HELD: the panel of the running mean is low for the second time running, not saved', json.dumps(row['panel_mean']))
                    with log.open('a') as f:
                        f.write(json.dumps(dict(row, held=True)) + '\n')
                    break
                low_before = low_now
                save(f'weights-{step}' if step in keep or last or due else None)
                saved_at = time.time() if due or step in keep else saved_at
            elif number('SAVE_STEPS', 0) and not step % number('SAVE_STEPS', 0):  # While the parallel form is new (coordinator, Dec 31 23:2xZ): the state alone, no panel.
                save(None)
            row.update(graphics_gb=round(torch.mps.driver_allocated_memory() / 1e9, 1), footprint_gb=round(sft.loader.pool.watch.data['peak_with_parent_bytes'] / 1e9, 1))
            with log.open('a') as f:
                f.write(json.dumps(row) + '\n')
            say(json.dumps(row))
            fresh.save()
            if stop or last:
                break
            if plays and not steady and step - played_at >= number('LOOP_STEPS', 40):
                lessons.zero_grad(set_to_none=True)
                try:
                    plays.play(step)
                except (RuntimeError, TimeoutError) as error:  # The server may be gone; the lessons go on, and it is seen.
                    say('PLAYS FAILED', repr(error)[:400])
                played_at = step
            found, began = [], time.time()
    finally:
        if steady:
            plays.close()
        fresh.close()
        sft.close()
    say('LESSONS ENDED after step', step)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
