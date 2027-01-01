"""What decides success: the initial noise or the noise added while denoising? Measures only; nothing here is learned from.

usage: noise_check.py SERVER_FOLDER OUTPUT.json UPDATE    (LEGO_ROOT says where the data are; the server runs in training mode and serves nobody else)
16 fresh training starts at the front, 8 attempts each, four ways, all mixed in the same batches:
  A  initial noise differs per attempt, no added noise
  B  initial noise the same for all 8 attempts of a start (per decision number), added noise 0.1 differs
  C  both differ, exactly as in training
  D  initial noise as in B, no added noise; one random offset per attempt on the normalized targets of the five arm joints, the same in
     every row, held for 3 decisions from decision P on (after PACE-GRPO, arXiv 2612.17766). P is 0 to 3, the same for all attempts of
     a start, four starts each: the windows begin before the jaws close at 2.0 s. Attempt 0 of A is the same episode without an offset.
In A, B and D the seed of the renderer's noise and of the order of the pieces is the same for all 8 attempts, so only the noise in question differs. In C it varies, as in training.
A file noise_stop beside this script, or 50 minutes, ends it; what was played by then is reported.
OFFSET is in normalized units: 0.16 moves the hand by 5 mm (median) at row 15 of a chunk. The targets are relative to the last applied one,
so the offset grows along a chunk, and over 3 decisions it adds up unless the policy corrects it.
"""
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

H, WAYS, GROUPS, EACH, NOISE, MOST = Path(__file__).parent, 'ABCD', 16, 8, .1, 100
OFFSET, HELD, FIRSTS, NONE = .16, 3, 4, (0.,) * 5
CODE = Path('/Users/matt/lego-robot-rl-main')
say = lambda *a: print(time.strftime('%T'), *a, flush=True)


def derived(seed, number):
    """The seed ``play`` gives to decision ``number`` of an episode."""
    return int(np.random.SeedSequence([seed, number]).generate_state(1)[0]) & 0x7fffffff


def plan(starts, base):
    """The episodes, and for each decision seed that ``play`` will use: (seed of the initial noise, seed of the added noise, scale, seed of the input, offset)."""
    from so101.rollout_policy import Episode

    for base in range(base, base + 50):
        table, episodes, clash = {}, [], False
        for e in range(EACH):  # All starts and ways before the next attempt, so that an early end leaves them equally long.
            for g, start in enumerate(starts):
                seeds = {way: int(np.random.SeedSequence([base, g, e, i]).generate_state(1)[0]) for i, way in enumerate(WAYS)}
                first = int(np.random.SeedSequence([base, g, 0, 2]).generate_state(1)[0])  # Attempt 0 of C lends B its initial noise, and A and B their input seed.
                offset = tuple(float(v) for v in OFFSET * np.random.default_rng([base, g, e, 9]).standard_normal(5))
                for way in WAYS:
                    episodes.append(Episode(f'{way}-{g}-{e}-{base}', start, seed=seeds[way], keep_motion=True))
                    for n in range(MOST):
                        own, same = derived(seeds['C'], n), derived(first, n)
                        row = dict(A=(own, own, 0., same, NONE), B=(same, own, NOISE, same, NONE), C=(own, own, NOISE, own, NONE),
                                   D=(same, same, 0., same, offset if g % FIRSTS <= n < g % FIRSTS + HELD else NONE))[way]
                        key = derived(seeds[way], n)
                        clash |= table.setdefault(key, row) != row
        if not clash:
            return episodes, table
    raise RuntimeError('no base seed without a clash')


class Looks:
    """The render workers, given the planned input seed instead of the decision's own."""

    def __init__(self, renders, table):
        self.renders, self.table = renders, table

    def ask(self, key, folder, look):
        self.renders.ask(key, folder, dict(look, seed=self.table[look['seed']][3]))

    def __getattr__(self, name):
        return getattr(self.renders, name)


def noises(plans, shape, count):
    """[count + 1, rows, *shape]: the initial noise, then the added noise of every step. For C the very numbers ``sample_path`` draws."""
    import torch

    draw = lambda seed: torch.randn((count + 1, *shape), generator=torch.Generator().manual_seed(int(seed)))
    rows = []
    for initial, added, *_ in plans:
        row = draw(added)
        if initial != added:
            row[0] = draw(initial)[0]
        rows.append(row)
    return torch.stack(rows, 1)


def denoise(velocity, noise, scales, count):
    """``sample_path`` with a noise scale per row. With scale 0 a row follows the plain flow, as in evaluation."""
    import torch

    from so101.control_model.flow_rl import transition_distribution

    latent, kinds = noise[0], sorted(set(scales))
    for i in range(count):
        at = 1. - i / count
        speed = velocity(latent, torch.full((len(scales),), at, device=latent.device))
        following = torch.empty_like(latent)
        for scale in kinds:
            rows = torch.tensor([s == scale for s in scales], device=latent.device)[:, None, None]
            mean, std = transition_distribution(latent, speed, at, 1. / count, scale)
            following = torch.where(rows, mean + std * noise[i + 1], following)
        latent = following
    return latent


def planned_policy(loaded, table, device='mps', until=None):
    """A ``BatchPolicy`` that takes each row's noise from the plan."""
    from so101.rollout_policy import ROWS, BatchPolicy

    class Planned(BatchPolicy):
        def _decide(self, samples, seeds, noise_scale):
            import torch

            from so101.control_model.rl_update import tidy

            if until is not None and time.time() > until or (H / 'noise_stop').exists():
                raise TimeoutError('ended early')
            self.calls += 1
            tidy(0) if self.calls % 8 == 0 else tidy()
            real = len(samples)
            extra = next((size for size in self.sizes if size >= real), real) - real
            samples, seeds = [*samples, *[samples[-1]] * extra], [*seeds, *[seeds[-1]] * extra]
            plans, model = [table[seed] for seed in seeds], self.policy.model
            shape, count = (self.policy.config.chunk_size, self.policy.config.max_action_dim), self.policy.config.num_steps
            with torch.no_grad():
                noise = noises(plans, shape, count).to(self.device)
                chunk = denoise(model._rl_velocity_function(self.observation(samples)), noise, [row[2] for row in plans], count)
            chunk = chunk[:real, :, :6].float().cpu().numpy()
            chunk[:, :, :5] += np.array([row[4] for row in plans[:real]], np.float32)[:, None]
            return chunk, None

        def targets(self, chunk, previous_applied, limits):
            """What the usual policy sends, as a view of the whole plan, so that ``save_plans`` finds the rest of it."""
            from so101.trajectory_data import decode_actions, decode_joints, encode_joints

            last = encode_joints(previous_applied, limits).astype(np.float32)
            return decode_joints(decode_actions(chunk, last, self.normalization), limits)[:ROWS]

    return Planned(loaded, device)


def save_plans(episodes, folder):
    """One file per episode: for every decision its time, the target applied before it, the whole plan in radians and how many rows were carried out."""
    folder.mkdir(exist_ok=True)
    for episode in episodes:
        rows = [row for row in episode.decisions if 'targets' in row]
        if rows:
            np.savez(folder / f'{episode.name}.npz', time_s=np.array([row['time_s'] for row in rows]), applied_before_rad=np.array([row['applied'] for row in rows]),
                     plan_rad=np.array([row['targets'].base for row in rows]), rows_carried_out=np.array([row['rows'] for row in rows]))


def analyse(episodes, starts, about, hands=None):
    """Everything asked for, from the finished episodes. ``hands`` gives per start the hand's place in metres for joints in radians."""
    rng, by, first, places = np.random.default_rng(0), {}, {}, {}
    for episode in episodes:
        way, g = episode.name[0], int(episode.name.split('-')[1])
        by.setdefault((way, g), []).append(episode.success)
        at = g % FIRSTS if way == 'D' else 0  # Until then all attempts of D are the same.
        if len(episode.decisions) > at and 'targets' in episode.decisions[at]:
            rows = np.asarray(episode.decisions[at]['targets'])[[0, 14]]
            first.setdefault((way, g), []).append(np.degrees(rows))
            if hands:
                places.setdefault((way, g), []).append([1e3 * np.asarray(hands[g](row)) for row in rows])
    result = dict(about, starts=[dict(about['starts'][g], **{way: [sum(bool(s) for s in by.get((way, g), []) if s is not None), sum(s is not None for s in by.get((way, g), []))] for way in WAYS})
                                 for g in range(len(starts))], ways={})
    spread = {}
    for way in WAYS:
        pairs, values = [row[way] for row in result['starts']], []
        for s, n in pairs:
            values.append(s * (n - s) / (n * (n - 1)) if n > 1 else np.nan)  # Unbiased variance of success within the start.
        spread[way] = np.array(values)
        joints = [np.std(first[way, g], axis=0, ddof=1) for g in range(len(starts)) if len(first.get((way, g), [])) > 1]
        joints = np.sqrt(np.mean(np.square(joints), axis=0)) if joints else np.full((2, 6), np.nan)
        moved = [np.sqrt(np.var(places[way, g], axis=0, ddof=1).sum(-1)) for g in range(len(starts)) if len(places.get((way, g), [])) > 1]
        moved = np.sqrt(np.mean(np.square(moved), axis=0)) if moved else np.full(2, np.nan)
        result['ways'][way] = dict(hand_mm=moved.round(2).tolist(), some_success=sum(s > 0 for s, n in pairs if n), successes=sum(s for s, _ in pairs), episodes=sum(n for _, n in pairs), errors=sum(s is None for g in range(len(starts)) for s in by.get((way, g), [])),
                                   mixed=sum(0 < s < n for s, n in pairs), variance=float(np.nanmean(spread[way])), first_row_deg=joints[0].round(3).tolist(), row_15_deg=joints[1].round(3).tolist())
    picks = rng.integers(len(starts), size=(10000, len(starts)))  # Starts drawn again, the same ones for all ways.
    for a, b in (('B', 'C'), ('A', 'C'), ('B', 'A'), ('D', 'C'), ('D', 'B')):
        with np.errstate(all='ignore'):
            drawn = np.nanmean(spread[a][picks], 1) / np.nanmean(spread[b][picks], 1)
            result[f'variance_{a}_over_{b}'] = [float(np.nanmean(spread[a]) / np.nanmean(spread[b])), *(float(v) for v in np.nanpercentile(drawn, (5, 95)))]
    never = {way: {g for g, row in enumerate(result['starts']) if row[way][1] and row[way][0] == 0} for way in WAYS}
    result['never_here_but_there'] = {f'{a} {b}': len(never[a] - never[b]) for a in WAYS for b in WAYS if a != b}
    return result


def show(result):
    print('start: seconds before, mm beside | successes A B C D')
    for g, row in enumerate(result['starts']):
        print(f"{g:3}  {row['before_s']} s {row['offset_mm']:3} mm | " + '  '.join(f'{row[way][0]}/{row[way][1]}' for way in WAYS))
    for way, row in result['ways'].items():
        print(f"{way}{' (its first decision with the offset)' if way == 'D' else ''}: {row['successes']}/{row['episodes']}, {row['errors']} errors or unfinished, mixed {row['mixed']} of {len(result['starts'])}, at least one success at {row['some_success']}, variance within starts {row['variance']:.3f}\n"
              f"   spread of the first decision, degrees per joint (gripper last): row 1 {row['first_row_deg']}, row 15 {row['row_15_deg']}; hand, mm: {row['hand_mm']}")
    for name in (name for name in result if name.startswith('variance_')):
        print(name, '{:.2f} (90%: {:.2f} to {:.2f})'.format(*result[name]))
    print('starts with no success in the first way but some in the second:', result['never_here_but_there'])


def main():
    server, output, update = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    sys.path[:0] = [str(CODE / 'src'), str(CODE / 'scripts')]
    import torch
    import train_rl
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.episode_client import EpisodeClient
    from so101.off_path import robot_of
    from so101.rl_starts import Curriculum, Front
    from so101.rollout_policy import Renders, play
    from so101.sft_view import SftView, current
    from so101.trajectory_data import load_trajectory

    root, began = Path(os.environ['LEGO_ROOT']), time.time()
    data, run = root / 'data', root / 'outputs/grasp-rl-1/training'
    torch.mps.set_per_process_memory_fraction(train_rl.MOST_GRAPHICS_MEMORY / torch.mps.recommended_max_memory())
    client = EpisodeClient(server)
    info, sent, add = client.hello(), {}, client.add

    def noted(name, trajectory, late, *rest):
        sent[name] = dict(trajectory=trajectory, late=json.loads(json.dumps(late)))  # Exactly what the server gets.
        add(name, trajectory, late, *rest)

    client.add = noted
    if info['mode'] != 'training':
        raise SystemExit('fresh training starts need a server in training mode')
    state = torch.load(run / 'state.pt', map_location='cpu', mmap=True, weights_only=False)  # Only read.
    if state['update'] != update:
        raise SystemExit(f'the state is of update {state["update"]}, not {update}')
    front = state['curriculum']['fronts']['grasp']['before_s']
    say('weights after update', update, 'front', front, 'server', info)
    view = SftView(data / 'sft/revisions' / current(data / 'sft'))
    held = {view.report['segments'][key]['trajectory'] for key in view.report['validation_segments']}
    found = (load_trajectory(data / 'trajectories' / name) for name in sorted(row['trajectory'] for row in view.report['recordings'].values() if row['trajectory'] not in held and row['command'] == 'grasp'))
    folders = [t.folder for t in found if len(t.parts) < train_rl.SMALL and (t.doc.get('engine') or {}).get('settings')]
    seed = 770000 + update  # Not one of the run's.
    curriculum = Curriculum([], dict(grasp=Front(front, 4.5)), seed, easier=0, whole=0)
    stock = train_rl.Stock(client, curriculum, train_rl.Recordings(folders), 'grasp', seed, dict(easier=0, whole=0, front=2 * GROUPS))
    stock.fill()
    loaded = load_entity_checkpoint(run / f'weights-{update}', 'mps')
    loaded[0].float().eval()
    loaded[0].load_state_dict(state['model'])
    del state
    stock.wait(2 * GROUPS)  # All that were ordered, so that quick ones are not preferred.
    chosen = curriculum.choose(GROUPS)
    say(len(folders), 'recordings,', len(curriculum.starts), 'starts ready, refused', dict(stock.refused), '| loaded in', round(time.time() - began), 's')
    episodes, table = plan([start.name for start in chosen], seed)
    renders, played = Renders(4, loaded[1], loaded[2]), time.time()
    hands = [robot_of(load_trajectory(stock.known[s.name].folder)).hand for s in chosen]
    about = dict(update=update, front=front, noise=NOISE, offset=OFFSET, offset_deg=(OFFSET * np.asarray(loaded[2]['offset_std'])[[0, 14], :5]).round(3).tolist(), motion=str(server / 'motion'), plans=str(output.with_name(output.stem + '_plans')), starts=[dict(sent[s.name], name=s.name, folder=str(stock.known[s.name].folder), recording=s.recording, before_s=s.before_s, offset_mm=s.offset_mm, window=g % FIRSTS) for g, s in enumerate(chosen)])
    try:
        play(episodes, stock.known, [(client, info)], planned_policy(loaded, table, until=played + 3000), Looks(renders, table), NOISE)
    except TimeoutError as error:
        say('ENDED EARLY:', error)
    finally:
        result = analyse(episodes, chosen, dict(about, played_s=time.time() - played, finished=sum(e.outcome is not None for e in episodes)), hands)
        output.write_text(json.dumps(dict(result, each={e.name: e.outcome for e in episodes}), default=str))
        save_plans(episodes, output.with_name(output.stem + '_plans'))
        renders.close()
        client.finish()
    show(result)
    say(result['finished'], 'episodes in', round(result['played_s'] / 60, 1), 'min; all in', round((time.time() - began) / 60, 1), 'min; saved', output)


if __name__ == '__main__':
    main()
