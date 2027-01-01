"""Before a set of links goes: one file that lists it (path in the set, where it points), and one with its entries. usage: list_set.py NAME...   Prints only; deletes nothing."""
import gzip
import json
import os
from pathlib import Path
import sys

C = Path(os.environ['LEGO_ROOT']) / 'data/corrections'
O = Path(os.environ['LEGO_ROOT']) / 'data/correction-lists'
O.mkdir(exist_ok=True)
for name in sys.argv[1:]:
    assert '/' not in name and (C / name).is_dir(), name
    rows = []
    for folder, folders, files in os.walk(C / name):
        for entry in (*folders, *files):
            path = Path(folder) / entry
            if path.is_symlink():
                rows.append(f'{path.relative_to(C / name)}\t{os.readlink(path)}\n')
    rows.sort()
    out = O / f'{name}.tsv.gz'
    with gzip.open(out, 'wt') as f:
        f.writelines(rows)
    with gzip.open(out, 'rt') as f:
        again = f.readlines()
    assert again == rows, name
    current = C / name / 'sft/CURRENT.json'
    print(name, len(rows), 'links listed', out.stat().st_size // 1024, 'KB', json.loads(current.read_text())['revision'][:12] if current.exists() else '(no store)', flush=True)
