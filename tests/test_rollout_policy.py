"""Many episodes at once: every one is played in full whatever the slots do, and its noise is its own."""
from pathlib import Path
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('torch')

from so101.rollout_policy import ROWS, Episode, Known, World, Worlds, command_wobble, play
from so101.rollout_policy import Renders as RealRenders

LIMITS = np.tile([-2., 2.], (6, 1))


class Server:
    """Stands in for an episode server: episode n of start s ends after ``length[s]`` chunks, 5 frames into the last."""

    def __init__(self, length, slots, lag=lambda slot: 0, fail=(), lose=()):
        self.lose = lose
        self.length, self.lag, self.fail, self.running, self.open, self.begun, self.acts = length, lag, fail, {}, {}, [], []
        self.info = dict(slots=slots)

    def begin(self, slot, episode, start, keep_motion=False):
        assert slot not in self.running
        self.running[slot] = [episode, start, 0]
        self.begun.append(episode)
        self.open[slot] = [self.lag(slot), {}, {}]

    def act(self, slot, episode, targets, then=None):
        assert self.running[slot][0] == episode and slot not in self.open and targets.shape == (ROWS, 6)
        self.acts.append((episode, float(targets[1, 0])))
        now, info, arrays = self.running[slot], {}, {}
        now[2] += 1
        if now[2] == self.length[now[1]]:
            info['ended'] = dict(episode=episode, error='physics broke') if episode in self.fail else dict(episode=episode, success=now[1] == 'good')
            if episode not in self.fail:
                arrays['final_time_s'] = np.array([1 + ((now[2] - 1) * (ROWS - 1) + 5) / 30])
            del self.running[slot]
            if episode in self.lose:  # As after the loss of the server's process: an error, and the promised one does not begin.
                then = None
            if then:
                self.running[slot] = [*then[:2], 0]
                self.begun.append(then[0])
        self.open[slot] = [self.lag(slot), info, arrays]

    def answers(self):
        found = []
        for slot, (left, info, arrays) in list(self.open.items()):
            if left:
                self.open[slot][0] -= 1
                continue
            del self.open[slot]
            if slot in self.running:
                episode, start, chunk = self.running[slot]
                info = dict(info, episode=episode, start=start)
                arrays = dict(arrays, time_s=np.array([1 + chunk * (ROWS - 1) / 30]), joints=np.zeros((4, 6)), previous_applied=np.zeros((4, 6)),
                              arm_poses=np.zeros((1, 6, 7)), body_poses=np.zeros((1, 2, 7)))
            found.append((slot, info, arrays))
        return found


class Renders:
    def __init__(self):
        self.queue, self.busy = [], 0.

    @property
    def pending(self):
        return len(self.queue)

    def ask(self, key, folder, look):
        self.queue.append(pickle.loads(pickle.dumps((key, dict(seed=look['seed'], frame=look['frame'])))))  # As through a process.

    def ready(self, wait=0.):
        found, self.queue = self.queue[:3], self.queue[3:]
        return found


class Policy:
    def __init__(self):
        self.batches = []

    def decide(self, samples, seeds, noise_scale):
        assert [sample['seed'] for sample in samples] == seeds
        self.batches.append(len(samples))
        return np.array([np.full((50, 6), seed / 2 ** 31) for seed in seeds]), None

    def targets(self, chunk, applied, limits):
        return chunk[:ROWS]


def run(servers, count=20, **options):
    episodes = [Episode(f'e{i}', 'good' if i % 3 else 'bad', seed=100 + i) for i in range(count)]
    policy = Policy()
    clock = play(episodes, {name: Known(Path(name), LIMITS) for name in ('good', 'bad')}, [(server, server.info) for server in servers], policy, Renders(), **options)
    return episodes, policy, clock


def test_every_episode_runs_once_and_does_not_depend_on_slots_or_batches():
    length = dict(good=3, bad=5)
    one = Server(length, 1)
    alone, _, _ = run([one])
    many = [Server(length, 4, lag=lambda slot: slot * 7), Server(length, 3)]
    together, policy, clock = run(many, most=4)
    assert one.begun == [f'e{i}' for i in range(20)] and sorted(many[0].begun + many[1].begun) == sorted(one.begun)
    assert sorted(one.acts) == sorted(many[0].acts + many[1].acts) and len(set(value for _, value in one.acts)) == len(one.acts)
    for a, b in zip(alone, together):
        assert a.success is b.success is (a.start == 'good')
        assert len(a.decisions) == len(b.decisions) == length[a.start]
        assert [row['rows'] for row in a.decisions] == [row['rows'] for row in b.decisions] == [ROWS] * (length[a.start] - 1) + [6]
    assert clock['decisions'] == sum(policy.batches) == len(one.acts) and max(policy.batches) <= 4 and max(policy.batches) > 1


def test_an_episode_goes_only_to_a_server_that_has_its_start():
    length = dict(good=3, bad=5)
    first, second = Server(length, 2), Server(length, 4)
    episodes, _, _ = run([first, second], fits=lambda client, episode: (client is first) == (episode.start == 'bad'))
    names = {start: [e.name for e in episodes if e.start == start] for start in length}
    assert sorted(first.begun) == sorted(names['bad']) and sorted(second.begun) == sorted(names['good']) and all(e.success is (e.start == 'good') for e in episodes)


def test_the_wobble_of_the_commands_is_what_a_smoothing_takes_away():
    def commanded(path, extra=0.):
        """The path in radians, sent in chunks of which half a second is carried out, the last one for 6 rows."""
        episode, starts = Episode('e', 'good', 0), range(0, len(path) - ROWS, ROWS - 1)
        for at in starts:
            chunk = np.array(path[at:at + ROWS])
            chunk[-1] += 0. if at == starts[-1] else extra  # Replaced by the next chunk's first row.
            episode.decisions.append(dict(time_s=1 + at / 30, rows=6 if at == starts[-1] else ROWS, targets=chunk))
            chunk[episode.decisions[-1]['rows']:] += 9.  # Never carried out.
        return episode

    time = np.arange(301) / 30
    path = np.zeros((301, 6))
    path[:, :5] = np.radians(2. * np.sin(2 * np.pi * 5 * time))[:, None]
    path[:, 5] = np.arange(301) % 2  # The gripper does not count.
    expected = 2 * (1 - np.exp(-2 * np.pi ** 2 * 5 ** 2 * .075 ** 2)) / np.sqrt(2)
    assert command_wobble([commanded(path)]) == pytest.approx(expected, rel=.02)
    assert command_wobble([commanded(path, 3.)]) == command_wobble([commanded(path)])
    slow = np.repeat(np.radians(20 * np.sin(2 * np.pi * .1 * time))[:, None], 6, 1)
    assert command_wobble([commanded(slow)]) < .1 and command_wobble([Episode('none', 'good', 0)]) is None
    episodes, _, _ = run([Server(dict(good=3, bad=2), 3)], count=6)
    assert all(row['targets'].shape == (ROWS, 6) for episode in episodes for row in episode.decisions) and command_wobble(episodes) > 0


def test_piles_of_running_episodes_stay_open_however_many_and_others_only_up_to_the_limit():
    class Renderer:
        """Keeps piles as the real one does, and counts how often one had to be prepared."""
        kept, keep_piles, prepared = {}, 3, []

        def show(self, pile):
            if pile not in {key[0] for key in self.kept}:
                self.prepared.append(pile)
            self.kept[pile, ()] = self.kept.pop((pile, ()), None)
            while len(self.kept) > self.keep_piles:
                self.kept.pop(next(iter(self.kept)))

    renderer = Renderer()

    class Shown(World):
        def __init__(self, folder):
            self.pile, self.provider = f'pile of {folder}', SimpleNamespace(scene=None)

        def look(self):
            self.provider.scene = SimpleNamespace(renderer=renderer)  # It exists from the first look on.
            renderer.show(self.pile)

    worlds = Worlds(Shown, kept=3)
    # Thirty-two running episodes with piles of their own, all of them this worker's: nothing is loaded twice.
    running = {f'r{i}' for i in range(32)}
    for _ in range(3):
        for name in sorted(running):
            worlds.get(name, running).look()
    assert (worlds.loads, worlds.reloads, len(worlds.open)) == (32, 0, 32) and len(renderer.prepared) == 32
    # They end one after another. New ones come, and only the limit's worth of old ones is kept.
    for i in range(32):
        running = running - {f'r{i}'} | {f'n{i}'}
        worlds.get(f'n{i}', running).look()
        assert running & set(worlds.open) == {name for name in running if name in worlds.open} and all(f'r{k}' in worlds.open for k in range(i + 1, 32))
    for name in ('n30', 'n31'):
        worlds.get(name, {'n30', 'n31'}).look()
    assert list(worlds.open) == ['n29', 'n30', 'n31'] and {key[0] for key in renderer.kept} == {f'pile of {name}' for name in worlds.open}
    assert worlds.reloads == 0 and len(renderer.prepared) == 64
    worlds.get('r0', {'r0'}).look()
    assert (worlds.loads, worlds.reloads) == (65, 1) and renderer.prepared[-1] == 'pile of r0' and len(worlds.open) == 3


def test_a_worker_is_told_which_of_its_piles_are_in_use():
    renders = object.__new__(RealRenders)
    renders.jobs, renders.home, renders.shows, renders.pending = [[], []], {}, {}, 0
    renders.open, renders.asked, renders.last = {}, 0, [0., 0.]
    for queue in renders.jobs[:]:
        renders.jobs[renders.jobs.index(queue)] = SimpleNamespace(put=queue.append, got=queue)
    for slot, folder in enumerate('abcd'):
        renders.ask(slot, folder, {})
    renders.ask(0, 'e', {})  # Slot 0 goes on with another pile, so 'a' is free.
    renders.ask(2, 'c', {})
    assert renders.home == dict(a=0, b=1, c=0, d=1, e=0)
    assert [(job[1], job[3]) for job in renders.jobs[0].got] == [('a', {'a'}), ('c', {'a', 'c'}), ('e', {'c', 'e'}), ('c', {'c', 'e'})]
    assert [job[3] for job in renders.jobs[1].got] == [{'b'}, {'b', 'd'}]


def test_an_error_is_no_outcome_and_samples_are_kept_only_for_learning():
    episodes, _, _ = run([Server(dict(good=2, bad=2), 3, fail=('e4',))], count=6, keep=True)
    assert [episode.success for episode in episodes] == [False, True, True, False, None, True]
    assert all('sample' in row for episode in episodes for row in episode.decisions)
    assert not any('sample' in row for episode in run([Server(dict(good=2, bad=2), 3)], count=6)[0] for row in episode.decisions)


def test_a_lost_server_process_costs_only_the_episode_that_ran_in_it():
    server = Server(dict(good=2, bad=2), 3, fail=('e4', 'e9'), lose=('e4', 'e9'))
    episodes, _, _ = run([server], count=20)
    assert [episode.name for episode in episodes if episode.success is None] == ['e4', 'e9'] and sorted(server.begun) == sorted(f'e{i}' for i in range(20))


def test_a_silent_server_is_noticed():
    server = Server(dict(good=2, bad=2), 1, lag=lambda slot: 10 ** 9)
    with pytest.raises(TimeoutError, match='e0'):
        run([server], count=1, silence=.05)
