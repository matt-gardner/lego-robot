"""usage: run.sh /tmp/audit/loads.py BATCH_FOLDER   Loads every answer of a closed batch from its own folder, and asks the correction view's own rule (so101.corrections.refusal) whether training would take it. Counts both; anything but 'good' must be mended before a set is told."""
from collections import Counter
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, '/workspace/lego-loader/src')  # Has the trainer's newest rule for what a correction's entry must name.

from so101.corrections import refusal
from so101.sft_view import SftView, current, upcoming_piles
from so101.trajectory_data import load_trajectory

data = Path(os.environ['SO101_DATA'])
main, waiting = SftView(data / 'sft/revisions' / current(data / 'sft')), upcoming_piles(data / 'sft').values()
batch, count, ids = Path(sys.argv[1]), Counter(), set()
for name in (batch / 'use.txt').read_text().split():
    recording = load_trajectory(batch / 'trajectories' / name, piles=data / 'piles', robots=data / 'robot')
    ok = len(recording['tick_joint_positions_rad']) and recording.doc['success']
    why = refusal(recording.validate(), main, waiting) or ('its id is there twice' if recording.doc['recording_id'] in ids else '')
    ids.add(recording.doc['recording_id'])
    count['good' if ok and not why else 'BAD: ' + (why or 'no success')] += 1
print(batch.name, dict(count))
