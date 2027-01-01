"""Deletes what Matt agreed to (Jan 1 18:02Z "yes, go ahead"), one path at a time, each checked again just before. Lowest disk priority; waits while he plays or the page's model loads.
usage: clean_go.py LIST.tsv [go]        LIST: path below lego-robot <TAB> why, one a line. Without "go" it only says what it would do.
Refused: anything kept or read (clean_plan.py), anything a kept folder links to unless the line says LINKS-OK: reason, a file in use, a path that is a link, too short or outside."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import clean_plan
from folder_sizes import busy
from link_map import ROOT, unit

LOG = Path(ROOT) / 'planner/results/clean-up-done.txt'
FILES = r'data/outputs/[^/]+/(training/)?(training_state|state|state-previous)\.pt$|planner/other-commands/standard-(n3|c1)/attempts/(motion|decisions)$|planner/other-commands/(loop-[1-4]|dagger-[6-9])/attempts/(motion|decisions|states)$|data/outputs/(turn-mix(-[2-6])?|half-(25|50)|lie-mean|dagger-[1-3]|clean-corrections|look-first-and-clean|seen-box-from-g|big-run-from-mask)/training/averaged/model\.pt$|data/outputs/seen-check-a2941810/training/best/model\.pt$|data/outputs/entity-sft-corrections-1/training/model\.pt$'  # The weights: Matt's "Delete them", a6d43fcf, 18:10:47Z; logs and settings stay.
# Also parts of kept folders that may go by name (rule 4; old standard tests, counts written down; plays of finished rounds, their lessons lie elsewhere in the folder and attempts.jsonl stays).
NEVER = r'data/outputs/(loop-1-fork-390|c-1|loop-1-live|grpo-1)(/|$)|data/outputs/loop-1/state\.pt$'


def main(listed, go=False):
    rows, why, sources, _ = clean_plan.main()
    used = subprocess.run(['lsof', '-w', '-F', 'n'], capture_output=True, text=True).stdout.splitlines()
    used = {line[1:] for line in used if line.startswith('n' + ROOT)}
    freed = 0.
    for line in Path(listed).read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        name, reason = line.split('\t')
        path, own = Path(ROOT) / name, unit(f'{ROOT}/{name}')
        linked = {s: n for s, n in sources.get(own, {}).items() if why.get(s) and s != own}
        wrong = ('not there' if not path.exists() else 'a link' if path.is_symlink() else 'path' if '..' in name or name.count('/') < 2 and not re.match(r'planner/(EVALUATION-ONLY-[a-z0-9-]+|attempts(-21)?)$', name) or os.path.realpath(path) != str(path) else 'never' if re.match(NEVER, name)
                 else f'kept: {why[own]}' if why.get(own) and not re.match(FILES, name) and 'LINKS-OK' not in reason else 'folder above the unit' if own != name and not re.match(FILES, name)
                 else f'links from {linked}' if linked and 'LINKS-OK' not in reason and not re.match(FILES, name) else 'in use' if any(u == str(path) or u.startswith(f'{path}/') for u in used) else None)
        if wrong:
            print('NOT', name, '|', wrong, flush=True)
            continue
        if not go:
            print('would delete', name, flush=True)
            continue
        while busy():
            time.sleep(5)
        before, began = shutil.disk_usage(ROOT).free, time.time()
        gb = int(subprocess.run(['taskpolicy', '-b', '-d', 'throttle', 'du', '-xsk', str(path)], capture_output=True, text=True).stdout.split()[0]) / 1048576
        work = subprocess.Popen(['taskpolicy', '-b', '-d', 'throttle', 'nice', '-n', '19', 'rm', '-rf', '--', str(path)])
        halted = False
        while work.poll() is None:
            if busy() != halted:
                halted = not halted
                work.send_signal(17 if halted else 19)  # SIGSTOP, SIGCONT on macOS.
            time.sleep(.3)
        if path.exists():
            print('STILL THERE', name, flush=True)
            continue
        freed += gb
        with LOG.open('a') as file:
            file.write(f"{time.strftime('%FT%TZ', time.gmtime())}\ta2941810\t{gb:.2f} GB\t{path}\t{reason}\n")
        print(f'{gb:.2f} GB {name} in {time.time() - began:.0f} s', flush=True)
    print('OVER', round(freed, 1), 'GB by name;', round(shutil.disk_usage(ROOT).free / 2 ** 30), 'GiB free', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:] == ['go'])
