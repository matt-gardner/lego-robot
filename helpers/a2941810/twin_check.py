"""Reads 21f1f7ff's sample of twins as training would, in a throwaway folder: what is accepted, which twins are drawn together. Never for training. usage: twin_check.py SAMPLE SCRATCH"""
from collections import Counter
import os
from pathlib import Path
import sys

sys.path[:0] = ['/Volumes/App Storage/lego-robot-data/outputs/scratch-a2941810/code-pairs/src']
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows, publish_corrections
from so101.sft_view import SftView, current

sample, scratch, data = Path(sys.argv[1]), Path(sys.argv[2]), Path(os.environ['LEGO_ROOT']) / 'data'
(scratch / 'corrections/twins').mkdir(parents=True)
for path in data.iterdir():
    if path.name != 'corrections':
        (scratch / path.name).symlink_to(path)
(scratch / 'corrections/twins/trajectories').symlink_to(sample / 'trajectories')
_, skipped = publish_corrections(scratch / 'corrections/twins', SftView(data / 'sft/revisions' / current(data / 'sft')))
s = Snapshot(scratch / 'corrections/twins/sft')
entries = s.view.report['corrections']
print(len(entries), 'accepted, left out:', skipped, Counter((e.get('closing_state'), e.get('stay'), e['moment'], e['same_state']) for e in entries.values()))
w, together, single = CorrectionWindows(s, seed=1, at_decision=.8, groups=int(os.environ.get('GROUPS_', 0)), turned=1), Counter(), Counter()
for _ in range(500):
    keys = w.draw(int(os.environ.get('PER', 6)))
    states = Counter(w.state_of.get(key) for key in keys)
    for state, n in states.items():
        if state and n > 1:
            together[state, tuple(sorted(s.segments[s.data[key][2]][0]['recording_id'][-40:] for key in keys if w.state_of.get(key) == state))] += 1
for pair, n in sorted(together.items()):
    print(n, pair)
