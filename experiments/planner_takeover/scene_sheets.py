"""Pictures of some scenes, all answers of a scene below each other. usage: scene_sheets.py DATA AUDIT_DIR OUT_PREFIX [--scenes 6] [--seed 1]"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import place_error
import cv2
import numpy as np

from hand_sheets import row_of
from so101 import pose_picture

parser = argparse.ArgumentParser()
parser.add_argument('data', type=Path)
parser.add_argument('audit', type=Path)
parser.add_argument('out')
parser.add_argument('--scenes', type=int, default=6)
parser.add_argument('--seed', type=int, default=1)
args = parser.parse_args()
place_error.begin(args.data)
pose_picture.PALE = ((.93, .93, .92), (.86, .86, .85), (.79, .79, .78))
scenes = defaultdict(list)
for row in map(json.loads, (args.audit / 'rows.jsonl').read_text().splitlines()):
    if 'error' not in row and not row['named']:
        entry = json.loads((Path(row['folder']) / 'trajectory.json').read_text())['correction']
        scenes[(entry.get('turned') or entry['turned_hand'])['id']].append(row)
names = sorted(name for name, rows in scenes.items() if len(rows) >= 2)
for n, k in enumerate(np.random.default_rng(args.seed).permutation(len(names))[:args.scenes]):
    rows = sorted(scenes[names[k]], key=lambda row: row['start_turn'])
    cv2.imwrite(f'{args.out}-{n + 1}.png', np.vstack([row_of(args.data, Path(row['folder']), f"{row['pile']} turn {row['start_turn']:.0f}") for row in rows])[..., ::-1])
    print(n + 1, names[k], [round(row['start_turn']) for row in rows])
