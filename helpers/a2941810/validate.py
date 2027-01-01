"""The 106 validation grasps of the RL run with other weights: same starts, same noise, compared one by one. A small guest beside the Gallery, as rollouts.py.

usage: validate.py play OUT SERVER     SERVER in evaluation mode; WEIGHTS (relative to outputs) names the weights; may be stopped and started again
       validate.py compare OUT [OUT]   against the start (45/106) and update 25 (48/106) of the RL run, or against another OUT
The files rollouts_go, rollouts_off and rollouts_over beside this script count here too.
"""
from collections import Counter, defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

import rollouts as r

OLD = r.ROOT / 'outputs/grasp-rl-1/training/evaluations.jsonl'


def old(update):
    """``{(start, number, seed): success}`` as the RL run played them; number and seed make the noise."""
    row = next(row for row in map(json.loads, OLD.read_text().splitlines()) if row['update'] == update)
    return {(start, *map(int, name.split('-')[-2:])): success for name, (start, success) in row['each'].items()}


def lines(out):
    path = out / 'attempts.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def play_all(out, server, *more_servers):
    import psutil
    import torch
    from train_rl import SMALL, fixed_starts
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import Episode, Known, Renders, play
    from so101.sft_view import SftView, current
    from so101.trajectory_data import load_trajectory

    out.mkdir(parents=True, exist_ok=True)
    data, began, paths = Path(os.environ.get('RECORDINGS', r.ROOT / 'data')), time.time(), {}
    listed_as = {}  # For the model's own attempts: what the start is, in every line from the beginning, as others read along.
    if 'STARTS' in os.environ:  # A list of wide_starts.py; COMMANDS keeps some of it.
        listed = [row for row in json.loads(Path(os.environ['STARTS']).read_text()) if row['command'] in os.environ.get('COMMANDS', row['command']).split() and ('TEST_KINDS' not in os.environ or row.get('test_kind') in os.environ['TEST_KINDS'].split() + [None])][:int(os.environ.get('FIRST_ROWS', 10 ** 6))]
        rows = {row['name']: (load_trajectory(data / 'trajectories' / row['trajectory']), row['late'], row['kind']) for row in listed}
        if os.environ.get('COLLECT') == '1':
            listed_as = {row['name']: dict(row, for_score=False) for row in listed}
        wanted, paths = {(row['name'], row.get('number', 0), row['seed']): None for row in listed}, {row['name']: row['trajectory'] for row in listed}
    else:
        wanted = old(0)
        view = SftView(data / 'sft/revisions' / current(data / 'sft'))
        held = {view.report['segments'][key]['trajectory'] for key in view.report['validation_segments']}
        names = sorted(row['trajectory'] for row in view.report['recordings'].values() if row['trajectory'] in held and row['command'] == 'grasp')
        found = [t for t in (load_trajectory(data / 'trajectories' / name) for name in names) if len(t.parts) < SMALL and (t.doc.get('engine') or {}).get('settings')]
        rows = fixed_starts(found, ('grasp',))
        missing = {start for start, _, _ in wanted} - set(rows)
        if missing:
            raise SystemExit(f'{len(missing)} of the old starts are not made any more: {sorted(missing)[:3]}')

    folder = r.ROOT / 'outputs' / os.environ['WEIGHTS']
    if 'FAILED' in os.environ:  # A diagnosis: late starts that failed in that set, the kinds of start in turn; REPEAT gives them other noise.
        lost, turns = defaultdict(list), []
        for line in lines(Path(os.environ['FAILED'])):
            if not line['success'] and 'whole' not in line['kind']:
                lost[line['kind']].append((line['start'], line['number'], line['repeat']))
        while any(lost.values()):
            turns += [lost[kind].pop(0) for kind in sorted(lost) if lost[kind]]
        wanted = {(start, number, repeat + int(os.environ.get('REPEAT', 0))): None for start, number, repeat in turns[:int(os.environ.get('COUNT', 30))]}
    if 'ROWS' in os.environ:  # Rows of each plan carried out: 16 are half a second.
        from so101 import rollout_policy
        rollout_policy.ROWS = int(os.environ['ROWS'])
    weights = dict(name=os.environ['WEIGHTS'], sha256=hashlib.sha256((folder / 'model.pt').read_bytes()).hexdigest())
    if 'PLANS_NEAR' in os.environ:
        weights['plans'] = f"{os.environ['PLANS_NEAR']} draws near the piece, {os.environ['PLANS_AS']}"
    if 'TOLD' in os.environ:  # For a model with a seen command: the errors in what it is told, {} for none. Seeds and starts fix them, so a repeated play gets the same.
        weights['told'] = json.loads(os.environ['TOLD'])
    if any(line['weights'] != weights for line in lines(out)):
        raise SystemExit('this folder holds attempts of other weights')
    if 'ONLY_KIND' in os.environ:  # A diagnosis: this kind alone, with the starts and seeds of the whole test.
        wanted = {key: value for key, value in wanted.items() if rows[key[0]][2] == os.environ['ONLY_KIND']}
        rows = {name: row for name, row in rows.items() if name in {key[0] for key in wanted}}
    if 'FIRST' in os.environ:  # A check: this many, successes and failures in turn, each of another start.
        sides, chosen = {True: [], False: []}, []
        for key, success in wanted.items():
            sides[bool(success)].append(key)
        while len(chosen) < int(os.environ['FIRST']):
            own = sides[len(chosen) % 2 == 0]
            chosen.append(next(key for key in own if key[0] not in {c[0] for c in chosen} and (rows[key[0]][2] not in {rows[c[0]][2] for c in chosen[-2:]})))
        wanted = {key: wanted[key] for key in chosen}
    state = r.H / 'servers' / server.name  # Several runs of this script share one server, and it counts its requests.
    state.mkdir(parents=True, exist_ok=True)
    client, hello = r.client_class()(server, state / 'client.json'), state / 'server.json'
    if hello.exists() and json.loads(hello.read_text())['server'] == str(server):
        info = json.loads(hello.read_text())['info']
        client.empty()
    else:
        info = client.hello()
        hello.write_text(json.dumps(dict(server=str(server), info=info)))
    wanted_mode = 'training' if os.environ.get('COLLECT') == '1' else 'evaluation'  # COLLECT=1: the model's own attempts on training piles, to be corrected; never a score.
    if info['mode'] != wanted_mode:
        raise SystemExit(f'the server must run in {wanted_mode} mode')
    r.say('server', info, '| weights', weights)

    others, home_of = [], {}  # Further servers with starts of the same list, prepared already: each start is played where it is.
    for folder_ in more_servers:
        own = r.H / 'servers' / folder_.name
        told_ = json.loads((own / 'server.json').read_text())
        if told_['server'] != str(folder_) or told_['info']['mode'] != wanted_mode:
            raise SystemExit(f'another server than {folder_}, or in another mode')
        other = r.client_class()(folder_, own / 'client.json')
        other.empty()
        others.append((other, told_['info'], folder_))
        home_of.update({name: other for name, state_ in json.loads((own / 'starts.json').read_text()).items() if state_ == 'ready'})

    known, starts, last_word = {}, {start for start, _, _ in wanted}, time.time()
    # The server prepares one start at a time, some seconds each, and keeps it. So each is asked for once, those of later blocks (AHEAD) already now.
    asked_file = state / 'starts.json'
    asked = json.loads(asked_file.read_text()) if asked_file.exists() else {}

    def ask(name, trajectory, late):
        if name not in asked:
            client.add(name, trajectory, late)
            asked[name] = 'asked'
            asked_file.write_text(json.dumps(asked))

    for start in home_of.keys() & starts:
        if asked.get(start, 'ready') != 'ready':
            raise SystemExit(f'{start} was asked for on two servers')
    here = {start for start in starts if start not in home_of or asked.get(start) == 'ready'}
    home_of = {start: other for start, other in home_of.items() if start not in here}
    for start in sorted(here):
        trajectory, late, _ = rows[start]
        ask(start, paths.get(start, f'{trajectory.folder.parent.name}/{trajectory.folder.name}'), late)
    if 'AHEAD' in os.environ:
        for row in json.loads(Path(os.environ['AHEAD']).read_text()):
            ask(row['name'], row['trajectory'], row['late'])
    while True:
        for answer in client.prepared():
            asked[answer['start']] = 'ready' if answer.get('ready') else 'refused: ' + answer['refused']
            asked_file.write_text(json.dumps(asked))
        if all(asked[start] != 'asked' for start in here):
            break
        time.sleep(.1)
    refused = {start: asked[start] for start in here if asked[start] != 'ready'}
    for start, why in refused.items():
        r.say(start, why[:150])
        if not paths:
            raise SystemExit('it was played before and is refused now')
    known = {start: Known(rows[start][0].folder, rows[start][0].joint_limits) for start in starts if start not in refused}
    r.say(len(known), 'starts ready,', len(refused), 'refused')
    wanted = {key: value for key, value in wanted.items() if key[0] in known}

    renders = loaded = policy = None
    guest = r.Guest(lambda: [p.pid for p in renders.processes] if renders else [])
    torch.mps.set_per_process_memory_fraction((14 if r.MOST > 12 else 10) * 2 ** 30 / torch.mps.recommended_max_memory())
    errors = Counter()
    while True:
        done = {(line['start'], line['number'], line['repeat']) for line in lines(out)}
        left = [key for key in wanted if key not in done and errors[key] < 2]
        if not left or (r.H / 'rollouts_finish').exists():
            break
        if guest.wish() == 'release' or (renders is None and psutil.virtual_memory().available / 1e9 < r.ROOMY):
            guest.state = 'off'
            time.sleep(5)
            if time.time() - last_word > 1200:
                client.drop('nothing')  # The server ends after two hours without a word.
                last_word = time.time()
            continue
        last_word = time.time()
        if renders is None:
            r.SWAP = psutil.swap_memory().used / 1e9
            loaded = load_entity_checkpoint(folder, 'mps')
            loaded[0].float().eval()
            policy = r.policy_class()(loaded, sizes=tuple(sorted({4, 8, r.MOST})))
            seen = getattr(loaded[1], 'seen_command', False)
            if seen != ('TOLD' in os.environ):
                raise SystemExit('TOLD goes with a model that has a seen command, and only with one')
            if seen:
                from so101.control_model.seen_command import Errors
                told = dict(errors=Errors(**json.loads(os.environ['TOLD'])))
            policy.guest, renders = guest, Renders(r.WORKERS, loaded[1], loaded[2], kept=4, **(told if seen else {}))
            if 'PLANS_NEAR' in os.environ:
                from many_plans import several
                several(policy, renders, int(os.environ['PLANS_NEAR']), os.environ['PLANS_AS'], -.1, r.say)
            r.say('model loaded')
        tag, saved = f'e{int(time.time())}', set()
        pairs = [(Episode(f'{tag}-{number}-{seed}', start, seed=1000 * (seed + int(os.environ.get('SEED_SHIFT', 0))) + number, keep_motion=True), (start, number, seed)) for start, number, seed in left]

        policy.moves = {int(np.random.SeedSequence([episode.seed, step]).generate_state(1)[0]) & 0x7fffffff: (listed_as[key[0]]['pose'], step) for episode, key in pairs if 'pose' in listed_as.get(key[0], {}) for step in (0, 1)}

        def finished():
            for episode, key in pairs:
                if episode.outcome is None or episode.name in saved:
                    continue
                saved.add(episode.name)
                if episode.success is None:
                    errors[key] += 1
                    r.say(episode.name, 'error:', str(episode.outcome.get('error'))[:150])
                    continue
                trajectory, late, kind = rows[key[0]]  # Also keeps every plan and the motion, for looking at how attempts fail.
                extra = {key: value for key, value in listed_as.get(key[0], {}).items() if key not in ('name', 'number', 'seed', 'command', 'kind', 'late', 'target', 'goal', 'trajectory')}
                r.save(out, episode, dict(**extra, start=key[0], number=key[1], repeat=key[2], kind=kind, command=trajectory.command['phrase'], target=trajectory.command['target_index'], goal=trajectory.command['goal_xy'],
                                          pile=trajectory.folder.parent.name, trajectory=paths.get(key[0], f'{trajectory.folder.parent.name}/{trajectory.folder.name}'), late=late), next((folder_ for other, _, folder_ in others if other is home_of.get(key[0])), server), weights)

        guest.finished = finished
        try:
            most = r.SLOTS // (1 + len(others))  # The slots are shared, so together no more than on one server.
            sides = [(client, dict(info, slots=min(most, info['slots'])))] + [(other, dict(told_, slots=min(most, told_['slots']))) for other, told_, _ in others]
            shared = dict(fits=lambda side, episode: side is home_of.get(episode.start, client)) if others else {}
            r.say('times', play([episode for episode, _ in pairs], known, sides, policy, renders, keep=True, most=r.MOST, silence=4 * 3600., more=lambda: not (r.H / 'rollouts_finish').exists(), **shared))
        except r.Release as why:
            r.say('gives the memory back:', why)
            if (r.H / 'rollouts_go').exists() and not any((r.H / name).exists() for name in ('rollouts_off', 'guest_off', 'rollouts_over')):
                (r.H / 'rollouts_over').write_text(f'{why}\n')
        finally:
            finished()
        client.empty()
        for other, _, _ in others:
            other.empty()
        if guest.wish() == 'release':
            renders.close()
            renders = loaded = policy = None
            gc.collect()
            torch.mps.empty_cache()
            guest.state = 'off'
            r.say('memory given back; waits')
    if os.environ.get('FINISH') == '1':
        client.finish()  # Ends the server.
    if renders:
        renders.close()
    r.say(len(lines(out)), 'of', len(wanted), 'attempts,', sum(errors.values()), f'errors, {(time.time() - began) / 60:.0f} min, at most {guest.peak:.1f} GB')
    compare(out)


def compare(out, other=None):
    import numpy as np

    new = {(line['start'], line['number'], line['repeat']): line for line in lines(out)}
    against = {str(other): {(line['start'], line['number'], line['repeat']): line['success'] for line in lines(other)}} if other else {'start of the RL run (45/106)': old(0), 'update 25 (48/106)': old(25)}
    for name, before in against.items():
        both = [key for key in new if before.get(key) is not None]
        if not both:
            continue
        print(f'against {name}: {len(both)} attempts on both sides')
        groups = defaultdict(lambda: defaultdict(list))
        for key in both:
            for group in dict.fromkeys((new[key]['kind'], f"{new[key]['command']}, all", 'all')):
                groups[group][(new[key].get('trajectory') or key[0].replace('-', '/')).split('/')[0]].append((bool(before[key]), new[key]['success']))
        for group, piles in sorted(groups.items()):
            own, rng = [np.array(pairs, float) for pairs in piles.values()], np.random.default_rng(0)
            pairs = np.concatenate(own)
            text = f"  {group:36} before {pairs[:, 0].sum():3.0f}  now {pairs[:, 1].sum():3.0f}  of {len(pairs):3} | gained {(pairs[:, 1] > pairs[:, 0]).sum()} lost {(pairs[:, 1] < pairs[:, 0]).sum()}"
            if len(piles) > 5:  # Attempts on one pile are alike, so whole piles are drawn.
                change = [100 * np.diff(np.concatenate([own[i] for i in rng.integers(len(own), size=len(own))]).mean(0))[0] for _ in range(4000)]
                text += f' | change {100 * np.diff(pairs.mean(0))[0]:+.0f} points, 95% range over {len(own)} piles {np.percentile(change, 2.5):+.0f} to {np.percentile(change, 97.5):+.0f}'
            print(text)


if __name__ == '__main__':
    play_all(*map(Path, sys.argv[2:])) if sys.argv[1] == 'play' else compare(*map(Path, sys.argv[2:4]))
