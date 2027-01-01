"""Piles that are never taught and never start a task: one place for all scripts. ``never()`` reads the lists anew, as Matt's test piles are added while jobs run."""
import json
import re
from pathlib import Path

B, A = Path('/mnt/data/lego-planner-takeover'), Path('/tmp/audit')
O, QUEUE = B / 'other-commands', B / 'work/matt-queue'
LISTS = A / 'never.txt', A / 'far-test-piles.txt', B / 'results/reserved-not-to-be-used.txt', O / 'short-winner/piles.txt', B / 'results/unused-piles/probe.json', O / 'rl-measure-1/TASKS.txt', QUEUE / 'barred.txt', QUEUE / 'test-piles.txt', B / 'work/sight-sets/EVALUATION-ONLY-piles.txt'
ALWAYS = {'pile_0305'}  # Matt's test pile from 31 December, 20:06Z, whether or not the list of the queue is there.


def never():
    found = set(ALWAYS) | set(json.loads((O / 'dagger-7/barred-piles.json').read_text())['barred'])
    found |= set(json.loads((B / 'work/held-sets.json').read_text())['piles'])  # Held back by the trainer to measure the distance learning (a2941810): a lesson there is never drawn.
    for path in LISTS:  # A list that is missing stops everything: to go on without it could teach a pile that only measures.
        found |= set(re.findall(r'pile_\d+', path.read_text()))
    return found


if __name__ == '__main__':
    print(len(never()))
