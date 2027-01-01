#!/bin/bash
# usage: loop_look.sh BATCH   Draws the loop answers not drawn yet (rows in other-commands/loop-held-work of what is in answered-held.jsonl): /tmp/audit/loop-look/BATCH/*.jpg
S=/tmp/audit/loop-look; mkdir -p $S/$1-rows; touch $S/shown.txt
python3 - $S $1 <<'P'
import json, os, sys
from pathlib import Path
s, batch = Path(sys.argv[1]), sys.argv[2]
shown = set((s / 'shown.txt').read_text().split())
for line in open('/mnt/data/lego-planner-takeover/loop/answered-held.jsonl'):
    row = json.loads(line); name = row['trajectory'].split('/')[-1]
    if row.get('source') != 'play' or name in shown:
        continue
    work = Path('/mnt/data/lego-planner-takeover/other-commands/loop-held-work', row['from_attempt'])
    found = [f for rows in ('rows', '1/rows', '2/rows', '1s/rows', '2s/rows') for f in (work / rows).glob(f'*{name}*.pkl')]
    print(row['trajectory'], row['kind'], row['from_attempt'], len(found))
    for f in found:
        os.symlink(f, s / f'{batch}-rows' / f.name)
    with open(s / 'shown.txt', 'a') as file:
        file.write(name + '\n')
P
NICE=5 bash /tmp/audit/run.sh /tmp/audit/dagger_sheets.py $S/$1-rows $S/$1
