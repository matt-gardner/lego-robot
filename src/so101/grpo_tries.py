"""What a GRPO run keeps of its tries: files and a line for each, and the tries of a start that none solved for the planner."""
import json
from pathlib import Path
import shutil
import time

import numpy as np

from so101.episode_client import EpisodeClient

SEEN = 'images', 'history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask'


class SlotClient(EpisodeClient):
    """Remembers in a file what each slot is doing, so that a new process can empty and use the same play server."""

    def __init__(self, folder, memory):
        super().__init__(folder)
        self.now, self.memory = {}, Path(memory)
        old = json.loads(self.memory.read_text()) if self.memory.exists() else {}
        if old.get('server') == str(folder):
            self.changes = old['changes']
            self.number, self.now = ({int(slot): value for slot, value in old[key].items()} for key in ('number', 'now'))
            # A request that was sent and whose answer nobody took is still open.
            self.waiting = {slot: n for slot, n in self.number.items() if any((self.folder / f'{kind}-{slot}-{n}.npz').exists() for kind in ('act', 'seen'))}

    def _keep(self):
        part = self.memory.with_suffix('.tmp')
        part.write_text(json.dumps(dict(server=str(self.folder), changes=self.changes, number=self.number, now=self.now)))
        part.replace(self.memory)

    def _change(self, info):
        super()._change(info)
        self._keep()

    def _ask(self, slot, info, **arrays):
        super()._ask(slot, info, **arrays)
        self.now[slot] = self.now.get(slot) or 'asked'  # Until the answer names it.
        self._keep()

    def begin(self, slot, episode, start, keep_motion=False):
        super().begin(slot, episode, start, keep_motion)
        self.now[slot] = episode

    def answers(self):
        found = super().answers()
        for slot, info, _ in found:
            self.now[slot] = info.get('episode')
        if found:
            self._keep()
        return found

    def empty(self, patience=600.):
        until = time.time() + patience
        while self.waiting or any(self.now.values()):
            for slot, episode in self.now.items():
                if episode and slot not in self.waiting:
                    self.abandon(slot, episode)
            self.answers()
            time.sleep(.02)
            if time.time() > until:
                raise TimeoutError('the slots do not become free')


def save_try(folder, episode, row, server, weights, noise):
    """First the files, then the line, so that a line always means complete files. ``weights``: a dict that says which."""
    folder, server = Path(folder), Path(server)
    decisions = [d for d in episode.decisions if 'targets' in d]
    for part in ('decisions', 'motion'):
        (folder / part).mkdir(parents=True, exist_ok=True)
    arrays = dict(time_s=np.array([d['time_s'] for d in decisions]), applied_before_rad=np.array([d['applied'] for d in decisions]), plan_rad=np.array([d['targets'].base for d in decisions]),  # ``targets`` is a view of the whole plan.
                  rows_carried_out=np.array([d['rows'] if d is decisions[-1] else len(d['targets']) for d in decisions]), seed=np.array([d['seed'] for d in decisions]), roles=np.array([[str(r) for r in np.ravel(d['sample']['roles'])] for d in decisions]))
    arrays.update({key: np.array([np.asarray(d['sample'][key]) for d in decisions]) for key in SEEN})
    np.savez_compressed(folder / 'decisions' / f'{episode.name}.npz', **arrays)
    motion, states = server / 'motion' / f'{episode.name}.npz', server / 'states' / f'{episode.name}.states'
    if moved := motion.exists():
        shutil.move(motion, folder / 'motion' / motion.name)  # Not copied: what stayed with the server was nobody's to clear, 1.1 GB an update.
    if states.exists():
        (folder / 'states').mkdir(exist_ok=True)
        shutil.move(states, folder / 'states' / states.name)
    line = dict(attempt=episode.name, success=episode.success, **row, seed=episode.seed, decisions=len(decisions), motion=moved, weights=weights, added_noise=noise, outcome=episode.outcome)
    with (folder / 'attempts.jsonl').open('a') as file:
        file.write(json.dumps(line) + '\n')


def for_the_planner(attempts, names, engine, update, folder):
    """A start that none of its tries solved goes to the planner as a play of its loop: one or two tries, those that touched the piece longest, with their states, each start once.

    ``names``: the tries of that start. Returns the names handed over, or None if the start went before or no try has its files."""
    attempts, folder = Path(attempts), Path(folder)
    lines = {line['attempt']: line for line in map(json.loads, (attempts / 'attempts.jsonl').read_text().splitlines())}
    failed = [lines[n] for n in names if n in lines and lines[n]['success'] is False and lines[n]['motion'] and (attempts / 'motion' / f'{n}.npz').exists()]
    failed.sort(key=lambda row: ((attempts / 'states' / f"{row['attempt']}.states").exists(), (row['outcome'].get('progress') or {}).get('touched_target_ticks', 0), row['decisions']), reverse=True)
    listed = folder / 'attempts.jsonl'
    before = {row['start'] for row in map(json.loads, listed.read_text().splitlines())} if listed.exists() else set()
    if not failed or len(failed) < sum(n in lines and lines[n]['success'] is not None for n in names) or failed[0]['start'] in before:
        return None
    if any(line['added_noise'] is None or line.get('use') != 'training' for line in failed):
        raise ValueError('not a start for training')
    for line in failed[:2]:
        for part in ('decisions', 'motion'):
            (folder / part).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(attempts / part / f"{line['attempt']}.npz", folder / part / f"{line['attempt']}.npz")
        states = attempts / 'states' / f"{line['attempt']}.states"
        if states.exists():  # The planner begins from them instead of replaying.
            (folder / 'states').mkdir(exist_ok=True)
            shutil.copyfile(states, folder / 'states' / states.name)
            line = dict(line, states=f'states/{states.name}')
        line = dict(line, number=0, repeat=0, for_score=False, engine_sha256=engine, round=-1 - update, step=update, played_at=int(time.time()), from_rl=attempts.parent.name, tries_failed=len(failed))  # A round below 0 is none of the loop's own.
        with listed.open('a') as file:
            file.write(json.dumps(line) + '\n')
    return [line['attempt'] for line in failed[:2]]
