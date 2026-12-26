"""RL from late starts: practise the end of recorded motions and begin earlier as success rises. See docs/RL_REVERSE_CURRICULUM.md.

usage: train_rl.py DATA WEIGHTS OUTPUT --server FOLDER [--eval-server FOLDER] [--command grasp] [--front 2.5] [--updates 100]
       train_rl.py DATA WEIGHTS OUTPUT --control SECONDS [--eval-server FOLDER]

DATA is only read. WEIGHTS is a folder with model.pt. FOLDER is the exchange folder of one ``serve_episodes.py``,
in training mode for --server and evaluation mode for --eval-server. ``--control`` takes the same SFT steps and
evaluations without any episodes, for the given time of learning. OUTPUT gets log.jsonl, evaluations.jsonl, the weights
at every evaluation and a state from which the run continues when started again. A file OUTPUT/STOP ends it.
"""
import argparse
from collections import Counter
from collections.abc import Sequence
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
import psutil

LAST_ACTION = dict(grasp='close', place='place', view='view')  # Pushes wait for a corrected engine.
WHOLE = dict(phase='approach', offset_s=0.)
SMALL = 40  # Pieces.
MOST_GRAPHICS_MEMORY = 40 * 2 ** 30
OFFSETS = (5, 10, 15, 20)


class Recordings(Sequence):
    """Opened when asked for: thousands of open recordings take gigabytes."""

    def __init__(self, folders):
        self.folders = folders

    def __len__(self):
        return len(self.folders)

    def __getitem__(self, index):
        from so101.trajectory_data import load_trajectory

        return load_trajectory(self.folders[index])


class Stock:
    """Asks the server for starts ahead of need, so that choosing never waits for preparation."""

    def __init__(self, client, curriculum, recordings, command, seed, ahead, timed=False):
        self.timed, self.reference_s = timed, {}  # With ``timed``, how long each start's recording takes from there to its success.
        self.client, self.curriculum, self.recordings, self.command, self.ahead = client, curriculum, recordings, command, ahead
        self.rng, self.asked, self.known, self.refused, self.count = np.random.default_rng(seed), {}, {}, Counter(), 0
        self.tag = int(time.time())

    def fill(self):
        """Take in what is ready and order what will be missing."""
        from so101.policy_trial import DT, recorded_success_tick
        from so101.rl_starts import STEP_S
        from so101.rollout_policy import Known

        for row in self.client.prepared():
            start, trajectory = self.asked.pop(row['start'])
            if row.get('ready'):
                self.curriculum.starts.append(start)
                self.known[start.name] = Known(trajectory.folder, trajectory.joint_limits)
                if self.timed:
                    self.reference_s[start.name] = (recorded_success_tick(trajectory) - row['late']['tick']) * DT
            else:
                self.refused[row['refused'].split(':')[0]] += 1
        front = self.curriculum.fronts[self.command].before_s
        have = Counter(self.curriculum.place(start) for start in self.curriculum.starts if self.curriculum.used[start.name] < 1)
        have.update(self.curriculum.place(start) for start, _ in self.asked.values())
        for kind, wanted in self.ahead.items():
            for _ in range(max(0, wanted - have[kind])):
                before = None if kind == 'whole' else front if kind == 'front' else float(self.rng.uniform(0, max(front - STEP_S, 0)))
                self.order(before, beside=kind == 'front' and self.rng.random() < .5)

    def wait(self, count, patience=900.):
        """Until ``count`` starts can be chosen. After the front has moved, new ones must be proven first."""
        until = time.time() + patience
        self.fill()
        while not self.curriculum.ready(count):
            if time.time() > until:
                raise TimeoutError(f'not enough starts after {patience:.0f} s; {len(self.asked)} are still being prepared, refused: {dict(self.refused)}')
            time.sleep(.5)
            self.fill()

    def order(self, before, beside):
        from so101.off_path import beside_path
        from so101.policy_trial import start_tick
        from so101.rl_starts import Start

        for _ in range(20):
            trajectory = self.recordings[self.rng.integers(len(self.recordings))]
            late, size = dict(WHOLE) if before is None else dict(phase=LAST_ACTION[self.command], offset_s=-before), 0
            try:
                tick = start_tick(trajectory, **late)
            except ValueError:
                continue
            if beside:
                size = int(self.rng.choice(OFFSETS))
                change, why = beside_path(trajectory, int(np.searchsorted(trajectory.observation_ticks, tick)), size / 1e3, int(self.rng.integers(2 ** 31)))
                if why:
                    continue
                late['joint_offset'] = change.tolist()
            self.count += 1
            name = f's{self.tag}-{self.count}'  # New after a restart, so that old uses do not count for new starts.
            self.asked[name] = Start(name, self.command, trajectory.doc['recording_id'], before, size), trajectory
            self.client.add(name, f'{trajectory.folder.parent.name}/{trajectory.folder.name}', late)
            return
        raise RuntimeError(f'no recording allows a start {before} s before, beside={beside}')


class SftBatches:
    """The ordinary training stream, rendered live, one batch per call."""

    def __init__(self, store, policy, config, normalization, workers=2, off_path=0.):
        from so101.control_model.dense_wrist_provider import DenseProvider
        from so101.control_model.rolling_native_loader import NativeRolling
        from so101.control_model.rolling_resident import Snapshot
        from so101.control_model.simulation_dataset import EntityTrajectoryDataset

        snapshot = Snapshot(store)
        provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
        excluded = tuple(snapshot.view.split['validation'])

        def make(root):
            return EntityTrajectoryDataset(root, policy.config.chunk_size, config.history_steps, config.max_entities, normalization=normalization, excluded_sources=excluded,
                                           wrist_rgb_provider=provider, current_rgb_only=True, box_sights=config.box_sights)

        self.loader = NativeRolling(snapshot, make(snapshot.root), dict(pile_consumed_cursor=0, steps=[]), make, workers=workers, ahead=48, renderer={'samples': 256}, off_path=off_path, follow=False)  # One batch is used per update.
        self.policy, self.config, self.batch = policy, config, None
        # Other programs may take tens of gigabytes for minutes. That slows this run; only its own size may end it.
        self.loader.pool.watch.reserve = 0

    def loss(self):
        """Adds the batch's gradient in parts, which needs less memory and comes to the same. Returns the loss."""
        from so101.train_entity_sim import supervised_batch_losses

        if self.batch is None:  # Kept until it was used, in case the graphics memory runs out on the way.
            self.batch = self.loader.get_batch(32)[0]
        losses = supervised_batch_losses(self.policy, self.batch, self.config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=8, accumulate_gradients=True)[0]
        self.loader.committed(32)
        self.batch = None
        return losses['loss']


class Panel:
    """Action error in degrees on the validation recordings, as training reports it."""

    def __init__(self, root, config, normalization, output):
        from so101.control_model.dense_validation import DenseValidationPanel
        from so101.control_model.dense_wrist_provider import DenseProvider
        from so101.control_model.simulation_dataset import EntityTrajectoryDataset
        from so101.sft_view import SftView

        provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
        dataset = EntityTrajectoryDataset(root, 50, config.history_steps, config.max_entities, normalization=normalization, excluded_sources=tuple(SftView(root).report['train_segments']),
                                          wrist_rgb_provider=provider, current_rgb_only=True, box_sights=config.box_sights)
        self.panel, self.config = DenseValidationPanel(dataset, provider, output / 'panel', 961000 + 100000, root), config
        self.panel.build()

    def error(self, policy):
        import torch

        from so101.control_model.dense_validation import action_error

        with torch.no_grad():
            sampled, recorded = self.panel.sampled_actions(policy, self.config, 'mps', 'blind', (1., 1., .1), 0)
        return action_error(np.abs(sampled - recorded), self.panel.commands)


def fixed_starts(recordings, commands=('grasp', 'view', 'place')):
    """Validation starts that never change: late on the path, late 10 and 20 mm beside it, and the whole motion."""
    from so101.off_path import beside_path
    from so101.policy_trial import start_tick

    rows = {}
    for trajectory in recordings:
        command = trajectory.command['phrase']
        if command not in commands:
            continue
        times = dict(grasp=(1.5, 2.5), view=(2.,), place=(0., 1.))[command]
        for before in times:
            late = dict(phase=LAST_ACTION[command], offset_s=-before)
            try:
                frame = int(np.searchsorted(trajectory.observation_ticks, start_tick(trajectory, **late)))
            except ValueError:
                continue  # The recording is shorter than that.
            rows[f'{trajectory.doc["recording_id"]}-{before:g}'] = trajectory, late, f'{command} {before:g} s before'
            if command == 'place' or before != times[-1]:
                continue
            for size in (10, 20):
                change, why = beside_path(trajectory, frame, size / 1e3, int(trajectory.doc['recording_sha256'][:8], 16))
                if not why:
                    rows[f'{trajectory.doc["recording_id"]}-{before:g}-{size}mm'] = trajectory, dict(late, joint_offset=change.tolist()), f'{command} {before:g} s before, {size} mm beside'
        rows[f'{trajectory.doc["recording_id"]}-whole'] = trajectory, dict(WHOLE), f'{command} whole'
    return rows


class Memory:
    """The least memory the whole machine had available in each phase, looked at five times a second."""

    def __init__(self):
        self.name, self.least = 'start', {}
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        while True:
            free, name = psutil.virtual_memory().available / 1e9, self.name
            self.least[name] = min(self.least.get(name, free), free)
            time.sleep(.2)

    def phase(self, name):
        self.name = name

    def take(self):
        found, self.least = self.least, {}
        return {name: round(value, 1) for name, value in found.items()}


class Evaluation:
    def __init__(self, folder, recordings, commands, seeds=2):
        from so101.episode_client import EpisodeClient
        from so101.rollout_policy import Known

        self.client, self.seeds, self.kind, self.known, self.refused = EpisodeClient(folder), seeds, {}, {}, {}
        self.info, wanted = self.client.hello(), fixed_starts(recordings, commands)
        if self.info['mode'] != 'evaluation':
            raise SystemExit('the evaluation server must run in evaluation mode')
        for name, (trajectory, late, _) in wanted.items():
            self.client.add(name, f'{trajectory.folder.parent.name}/{trajectory.folder.name}', late)
        left = set(wanted)
        while left:
            for row in self.client.prepared():
                left.discard(row['start'])
                trajectory, _, kind = wanted[row['start']]
                if row.get('ready'):
                    self.kind[row['start']], self.known[row['start']] = kind, Known(trajectory.folder, trajectory.joint_limits)
                else:
                    self.refused[row['start']] = row['refused']
            time.sleep(.1)

    def run(self, policy, renders, tag):
        """Successes and episodes by kind of start, without exploration noise."""
        from so101.rollout_policy import Episode, play

        episodes = [Episode(f'{tag}-{i}-{seed}', name, seed=1000 * seed + i) for i, name in enumerate(self.kind) for seed in range(self.seeds)]
        play(episodes, self.known, [(self.client, self.info)], policy, renders)
        counts = {}
        for episode in episodes:
            row = counts.setdefault(self.kind[episode.start], [0, 0, 0])
            row[0] += bool(episode.success)
            row[1] += episode.success is not None
            row[2] += episode.success is None
        return dict(counts={kind: dict(successes=a, episodes=b, errors=c) for kind, (a, b, c) in sorted(counts.items())},
                    each={episode.name: [episode.start, episode.success] for episode in episodes})


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument('--server', type=Path)
    kind.add_argument('--control', type=float, metavar='SECONDS')
    parser.add_argument('--eval-server', type=Path)
    parser.add_argument('--command', choices=sorted(LAST_ACTION), default='grasp')
    parser.add_argument('--front', type=float, default=2.5)
    parser.add_argument('--updates', type=int, default=100)
    parser.add_argument('--groups', type=int, default=16)
    parser.add_argument('--each', type=int, default=8)
    parser.add_argument('--easier', type=float, default=0., help='share of groups that start later than the front')
    parser.add_argument('--whole', type=float, default=0., help='share of groups that start at the very beginning')
    parser.add_argument('--length-weight', type=float, default=0., help='in groups that succeed throughout, how much time beyond the recording\'s own counts against an episode')
    parser.add_argument('--noise', type=float, default=.1)
    parser.add_argument('--rates', type=float, nargs='*', default=(3e-7, 1e-6, 3e-6), help='compared on the first gradient; the largest that stays within half of --most-change is used')
    parser.add_argument('--learning-rate', type=float, default=1e-6, help='for the control, or without --rates; 1e-5 changed log-probabilities by 4.4 on average in one step')
    parser.add_argument('--sft-share', type=float, default=1., help='size of the SFT gradient relative to the policy gradient')
    parser.add_argument('--decisions', type=int, help='learn from this many random decisions per episode, weighted so that the gradient stays right on average')
    parser.add_argument('--batch', type=int, default=8, help='decisions per step of the gradient; 16 need about 30 GB beside the models')
    parser.add_argument('--most-change', type=float, default=.5)
    parser.add_argument('--most-error', type=float, default=1.1, help='the run ends if the SFT validation error exceeds this multiple of its first value')
    parser.add_argument('--evaluate-every', type=int, default=25)
    parser.add_argument('--render-workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    return parser.parse_args()


def main():
    args = arguments()
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '0')
    os.environ.setdefault('SO101_LDRAW_SOURCE', str((args.data / 'catalog/source').resolve()))
    import torch

    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint, save_entity_checkpoint
    from so101.control_model.rl_update import Learner
    from so101.episode_client import EpisodeClient
    from so101.rl_starts import Curriculum, Front
    from so101.rollout_policy import BatchPolicy, Episode, Renders, command_wobble, play
    from so101.sft_view import SftView, current
    from so101.trajectory_data import load_trajectory

    args.output.mkdir(parents=True, exist_ok=True)
    # Beyond this an allocation fails, and the run ends with its last state saved, before the machine runs short.
    torch.mps.set_per_process_memory_fraction(MOST_GRAPHICS_MEMORY / torch.mps.recommended_max_memory())
    state_file, began = args.output / 'state.pt', time.time()
    state = torch.load(state_file, map_location='cpu', weights_only=False) if state_file.exists() else None
    policy, config, normalization = loaded = load_entity_checkpoint(args.weights, 'mps')
    if config.seen_command:
        raise SystemExit('RL cannot yet tell a policy what a real robot would know (seen_command); its renders, its SFT batches and its panel need the errors')
    policy.float().eval()  # Small updates would be rounded away in half precision.
    policy.model.rl_train_full_model = True
    if state:
        policy.load_state_dict(state['model'])
    source = json.loads((args.weights / 'metadata.json').read_text())['source_checkpoint']
    learning, root = BatchPolicy(loaded), args.data.absolute() / 'sft/revisions' / current(args.data / 'sft')
    # The learner's own weights play the episodes. A copy in the saved half precision takes 10-25% less time per batch, but its
    # probabilities differ by more than the clip range in 31% of all denoising steps, and by the batch it happens to be in.
    acting = learning
    view = SftView(root)
    held = {view.report['segments'][key]['trajectory'] for key in view.report['validation_segments']}

    def small(validation, command=None):
        rows = [row['trajectory'] for row in view.report['recordings'].values() if (row['trajectory'] in held) == validation and command in (None, row['command'])]
        found = (load_trajectory(args.data / 'trajectories' / name) for name in sorted(rows))
        return Recordings([trajectory.folder for trajectory in found if len(trajectory.parts) < SMALL and (trajectory.doc.get('engine') or {}).get('settings')])

    renders, memory = Renders(args.render_workers, config, normalization), Memory()
    sft = SftBatches(args.data.absolute() / 'sft', policy, config, normalization, off_path=.5)  # As in the SFT runs.
    panel = Panel(root, config, normalization, args.output)
    evaluation = Evaluation(args.eval_server, small(True), (args.command,)) if args.eval_server else None
    learner = Learner(policy.parameters(), lambda samples: policy.model._rl_velocity_function(learning.observation(samples)), sft.loss, args.learning_rate,
                      most_change=args.most_change, batch=args.batch, device='mps', sft_share=args.sft_share, most_decisions=args.decisions, seed=args.seed,
                      length_weight=args.length_weight, tries=4, rates=() if args.control else args.rates, phase=lambda name: memory.phase(name))

    def fingerprint():
        """Of everything a restart must bring back exactly: weights, optimizer and curriculum."""
        found = hashlib.sha256(json.dumps([curriculum.state(), learner.sizes, learner.sft_weight], sort_keys=True, default=str).encode())
        optimizer = learner.optimizer.state_dict()
        for value in [*policy.state_dict().values(), *(row[key] for _, row in sorted(optimizer['state'].items()) for key in sorted(row))]:
            found.update(torch.as_tensor(value).detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
        return found.hexdigest()[:16] + f' rate {optimizer["param_groups"][0]["lr"]:g}'

    curriculum = Curriculum([], {args.command: Front(args.front, dict(grasp=4.5, place=3., view=2.9)[args.command])}, args.seed, easier=args.easier, whole=args.whole)
    first, learned = 0, 0.
    if state:
        learner.restore(state['learner'])
        curriculum.restore(state['curriculum'])
        first, learned = state['update'], state['learned_s']

    def note(name, row):
        with (args.output / name).open('a') as file:
            file.write(json.dumps(row) + '\n')
        print(json.dumps({key: value for key, value in row.items() if key != 'each'}), flush=True)
        # The launcher copies this one to the dashboard.
        rows = {kind: [json.loads(line) for line in (args.output / f'{kind}.jsonl').read_text().splitlines()] if (args.output / f'{kind}.jsonl').exists() else [] for kind in ('log', 'evaluations')}
        summary = dict(kind='control' if args.control else 'rl', command=args.command, steps=[row for row in rows['log'] if 'learned_s' in row], evaluations=rows['evaluations'], notes=[row for row in rows['log'] if 'learned_s' not in row])
        (args.output / 'summary.tmp').write_text(json.dumps(summary))
        (args.output / 'summary.tmp').replace(args.output / 'summary.json')

    def evaluate(update):
        errors = panel.error(policy)
        row = dict(update=update, learned_s=learned, sft_error=errors['arm_degrees'], sft_error_by_command={name: value['arm_degrees'] for name, value in errors['by_command'].items()},
                   front=curriculum.fronts[args.command].before_s)
        if evaluation:
            row.update(evaluation.run(acting, renders, f'v{update}-{int(time.time())}'), refused=len(evaluation.refused))
        save_entity_checkpoint(args.output / f'weights-{update}', policy, config, source, normalization, exist_ok=True)
        note('evaluations.jsonl', row)
        return row['sft_error']

    note('log.jsonl', dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), arguments={key: str(value) for key, value in vars(args).items()}, view=view.revision if hasattr(view, 'revision') else root.name, first=first, fingerprint=fingerprint()))
    start_error = state['start_error'] if state else evaluate(0)
    stock = client = None
    if args.server:
        client = EpisodeClient(args.server)
        info = client.hello()
        if info['mode'] != 'training':
            raise SystemExit('episodes to learn from need a server in training mode')
        stock = Stock(client, curriculum, small(False, args.command), args.command, args.seed + first, dict(easier=args.groups // 2 if args.easier else 0, whole=3 if args.whole else 0, front=3 * args.groups), timed=bool(args.length_weight))
        stock.wait(args.groups)
    update, why = first, 'an error'

    def save():
        torch.save(dict(update=update, learned_s=learned, start_error=start_error, model=policy.state_dict(), learner=learner.state(), curriculum=curriculum.state()), state_file.with_suffix('.tmp'))
        state_file.with_suffix('.tmp').replace(state_file)

    try:
        while update < args.updates or args.control:
            if (args.output / 'STOP').exists():
                why = 'stopped'
                break
            if args.control and learned >= args.control:
                why = 'control time used up'
                break
            update += 1
            row, now = dict(update=update), time.time()
            memory.phase('collect')
            if args.control:
                row.update(learner.sft_step())
            else:
                stock.wait(args.groups)
                row.update(wait_for_starts_s=time.time() - now)
                groups = [(start, [Episode(f'u{update}-{g}-{e}-{int(began)}', start.name, seed=int(np.random.SeedSequence([args.seed, update, g, e]).generate_state(1)[0])) for e in range(args.each)])
                          for g, start in enumerate(curriculum.choose(args.groups))]
                clock = play([episode for _, group in groups for episode in group], stock.known, [(client, info)], acting, renders, args.noise, keep=True)
                row.update(collect_s=time.time() - now, decide_share=clock['decide'] / clock['wall_s'], decisions_made=clock['decisions'], episodes_an_hour=3600 * args.groups * args.each / clock['wall_s'], mean_batch=clock['decisions'] / clock['batches'],
                           command_wobble_deg=command_wobble(episode for _, group in groups for episode in group), **renders.report())
                curriculum.record([(start, [episode.success for episode in group]) for start, group in groups], update)
                stock.fill()  # Prepared while the learner works.
                row.update(curriculum.summary(update))
                again = time.time()
                row.update(learner.update([group for _, group in groups], args.noise, [stock.reference_s[start.name] for start, _ in groups] if args.length_weight else None), learn_s=time.time() - again, refused=dict(stock.refused))
            learned += time.time() - now
            row.update(learned_s=learned, least_available_gb=memory.take(), process_peak_gb=sft.loader.pool.watch.data['peak_with_parent_bytes'] / 1e9)
            note('log.jsonl', row)
            due = learned // (args.control / 4) > (learned - time.time() + now) // (args.control / 4) if args.control else update % args.evaluate_every == 0
            if due:
                error = evaluate(update)
                if error > args.most_error * start_error:
                    why = f'the SFT validation error rose from {start_error:.2f} to {error:.2f} degrees'
                    break
            if due or not args.control:
                save()  # Every update, since one takes minutes and a stop may come at any time.
        else:
            why = 'all updates done'
        save()
    finally:
        note('log.jsonl', dict(ended=time.strftime('%Y-%m-%d %H:%M:%S'), why=why, update=update, fingerprint=fingerprint()))
        if client:
            client.finish()  # A continued run needs a fresh server folder.
        if evaluation:
            evaluation.client.finish()
        renders.close()
        sft.loader.close()


if __name__ == '__main__':
    main()
