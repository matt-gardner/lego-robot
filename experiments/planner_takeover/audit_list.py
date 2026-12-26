"""The lists for the audit: every grasp correction that is trained, by its own set, and every ordinary grasp recording for training. usage: audit_list.py ROUND DATA OUT_DIR"""
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys

from other_targets import reserved_piles
from collect_trajectories import ROBOT

HOME = '/mnt/data/lego-planner-takeover'
round_, data, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
jobs = []
for pile in sorted((round_ / 'trajectories').iterdir()):
    for link in sorted(pile.iterdir()):
        goal = os.readlink(link).replace('/Volumes/App Storage/lego-robot/planner', HOME)
        if found := re.search(r'/corrections/(grasp-[^/]+)/', goal):
            jobs.append(dict(set=found[1], folder=goal))
(out / 'corrections.json').write_text(json.dumps(jobs))
for name, n in sorted(Counter(job['set'] for job in jobs).items()):
    print(f'{n:>5} {name}')
print(len(jobs), 'corrections in', len({job['set'] for job in jobs}), 'sets; missing', sum(not Path(job['folder']).exists() for job in jobs))
names, hashes = reserved_piles(data)
plain = []
for path in sorted((data / 'trajectories').glob('pile_*/traj_*/trajectory.json')):
    doc = json.loads(path.read_bytes())
    if doc['command']['phrase'] == 'grasp' and doc['success'] and not doc['sft_exclusion'] and doc['pile_id'] not in names and doc['pile_sha256'] not in hashes and not doc.get('correction'):
        plain.append(dict(set='ordinary recordings', folder=str(path.parent), robot=doc['robot_sha256'] == ROBOT[6:70]))
(out / 'ordinary.json').write_text(json.dumps(plain))
print(len(plain), 'ordinary grasp recordings for training; with today\'s robot model', sum(job['robot'] for job in plain))
