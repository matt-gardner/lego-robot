"""Does the policy go where it is told? One state, several target pieces: its plans against our planner's.

Everything the policy gets is the same but the target's box, so a plan that follows pose and habit alone gives the same
answer for every target. Two numbers: the error of each plan, and ``separation``, how far the policy's plans for two
targets part, along the way in which the planner's do: 1 is as far as the planner's, 0 not at all.
"""
from collections import defaultdict
from itertools import combinations

import numpy as np

AHEAD = (15, 30, 50)  # Rows of a plan at which the hand is compared; 30 are a second.
APART = .01  # Metres between the planner's hands from which on a pair of targets says something.


def compare(states, plans, wanted, apart=APART, piles=None):
    """``states`` names each example's state, ``plans`` and ``wanted`` are the hand's positions [example, moment, 3] in metres.

    Medians over the pairs of each state first, then over the states of each of ``piles`` if given, then over those: a
    state with many targets or a pile with many states counts once.
    """
    plans, wanted = np.asarray(plans, float), np.asarray(wanted, float)
    groups = defaultdict(list)
    for i, state in enumerate(states):
        groups[state].append(i)
    share, pile_of = defaultdict(lambda: defaultdict(list)), dict(zip(states, piles or states, strict=True))
    right = []
    for state, own in groups.items():
        for moment in range(plans.shape[1]):
            found = []
            for a, b in combinations(own, 2):
                way = wanted[a, moment] - wanted[b, moment]
                if np.linalg.norm(way) >= apart:
                    found.append((plans[a, moment] - plans[b, moment]) @ way / (way @ way))
            if found:
                share[moment][pile_of[state]].append(float(np.median(found)))
        # Of each plan at its end: is the planner's hand for its own target the nearest of all targets'?
        if len(own) > 1:
            far = np.linalg.norm(plans[own, -1][:, None] - wanted[own, -1][None], axis=-1)
            right += (far.argmin(1) == np.arange(len(own))).tolist()
    error = np.linalg.norm(plans - wanted, axis=-1) * 1e3
    by_pile = {m: [float(np.median(own)) for own in share[m].values()] for m in share}
    return dict(states=len(groups), piles=len(set(pile_of.values())), examples=len(plans), error_mm=np.median(error, 0).round(1).tolist(), separation=[round(float(np.median(by_pile[m])), 3) if m in by_pile else None for m in range(plans.shape[1])],
                states_compared=[sum(map(len, share[m].values())) for m in range(plans.shape[1])], by_pile={pile: round(float(np.median(own)), 3) for pile, own in share[plans.shape[1] - 1].items()}, own_target_nearest=float(np.mean(right)) if right else None,
                chance=float(np.mean([1 / len(own) for own in groups.values() if len(own) > 1 for _ in own])) if right else None)


class SameState:
    """The states of one evaluation set, rendered once and kept in memory. ``evaluate`` samples each plan with noise that a state's targets share."""

    def __init__(self, store, make_dataset, *, seed=0, most=240, workers=1, renderer=None, pool=None, draws=2):
        from so101.corrections import EVALUATION, CorrectionBatches
        from so101.off_path import robot_of

        batches = CorrectionBatches(store, make_dataset, seed=seed, workers=workers, renderer=renderer, pool=pool, use=EVALUATION)
        try:
            entries, segments = batches.snapshot.view.report['corrections'], batches.snapshot.segments
            groups = {}  # Targets are compared within one command: another command is another task, not another target.
            for state, keys in batches.windows.states.items():
                for key in sorted(keys):
                    groups.setdefault(f'{batches.windows.command[key]}/{state}', []).append(key)
            groups = {state: keys for state, keys in groups.items() if len(keys) > 1}
            names = sorted(groups)
            names = [names[i] for i in np.random.default_rng(seed).permutation(len(names))]
            turn, order = defaultdict(int), {}  # In turn from each command, so that the largest set does not crowd out the others.
            for name in names:
                command = name.split('/')[0]
                order[name] = turn[command]
                turn[command] += 1
            names = sorted(names, key=order.get)[:most]
            keys = [key for name in names for key in groups[name]]
            self.samples = [packet['sample'] for packet in batches.packets(keys)]
            self.states, self.draws, self.where = [name for name in names for _ in groups[name]], draws, [batches.windows.where[key] for key in keys]
            self.seeds = [int(np.random.SeedSequence([seed, names.index(state)]).generate_state(1)[0]) & 0x7fffffff for state in self.states]
            self.robots, self.limits, self.piles, robots = [], [], [], {}
            for key in keys:
                recording = segments[batches.snapshot.data[key][2]][0]['recording_id']
                trajectory = batches.snapshot.view.trajectory(batches.snapshot.view.report['recordings'][recording]['trajectory'])
                robot = robots.setdefault(trajectory.doc['robot_sha256'], None) or robot_of(trajectory)
                robots[trajectory.doc['robot_sha256']] = robot
                self.robots.append(robot)
                self.piles.append(trajectory.doc['pile_id'])
                self.limits.append(trajectory.joint_limits)
        finally:
            batches.close()

    def hands(self, chunks, statistics):
        from so101.trajectory_data import decode_actions, decode_joints

        found = []
        for chunk, sample, robot, limits in zip(chunks, self.samples, self.robots, self.limits, strict=True):
            last = np.asarray(sample['history_action'])[-1] * np.asarray(statistics['action_std']) + np.asarray(statistics['action_mean'])
            rows = decode_joints(decode_actions(np.asarray(chunk, np.float32), last.astype(np.float32), statistics), limits)
            limits = np.asarray(limits)
            found.append([robot.hand(np.clip(rows[row - 1], limits[:, 0], limits[:, 1])) for row in AHEAD])
        return np.array(found)

    def evaluate(self, policy, config, device, mode, coefficients, statistics, batch=32):
        from torch.utils.data import default_collate

        from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses

        wanted, plans = self.hands([np.asarray(sample['actions'])[..., :6] for sample in self.samples], statistics), []
        with isolated_evaluation(policy, device):
            for draw in range(self.draws):
                chunks = []
                for low in range(0, len(self.samples), batch):
                    part = default_collate(self.samples[low:low + batch])
                    part['images'] = part['images'].float().div_(255)
                    chosen = supervised_batch_losses(policy, part, config, device, mode, False, 1., *coefficients, micro_batch_size=batch,
                                                     window_seeds=[(seed + 1000003 * draw) & 0x7fffffff for seed in self.seeds[low:low + batch]], sample_actions=True)
                    chunks.append(chosen.float().cpu().numpy())
                plans.append(self.hands(np.concatenate(chunks), statistics))
        plans = np.mean(plans, 0)
        result = dict(compare(self.states, plans, wanted, piles=self.piles), rows=list(AHEAD))
        for name, labels in (('moment', self.where), ('command', [state.split('/')[0] for state in self.states])):
            for value in sorted(set(labels)):
                own = [i for i, label in enumerate(labels) if label == value]
                result[value if name == 'moment' else f'command {value}'] = compare([self.states[i] for i in own], plans[own], wanted[own], piles=[self.piles[i] for i in own])
        return result
