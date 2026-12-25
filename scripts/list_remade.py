"""Which new recording took the place of which old one, after continue_commands.py --remake.

usage: list_remade.py OLD NEW

Writes NEW/replacements.json: ``{old id: {"new": id} or {"kept": why} or {"none": why}}``, as remake_corrections.py does.
``kept``: the old one stays right. ``none``: the planner has no answer of the new kind, or it may not be used. Old ones that
were not done yet, or whose state ended in an error, are counted and left out of the list.
"""
from collections import Counter
import json
from pathlib import Path
import sys

from continue_commands import UNCHANGED


def replacements(old, new):
    """``(list, ids not done yet)``."""
    rows = [(path, row) for path in sorted((old / 'states').glob('*.json')) for state in json.loads(path.read_text())['states'] for row in state['rows'] if row.get('saved') and Path(row['saved']).exists()]
    results = {path: json.loads(path.read_text()) for path in (new / 'states').glob('*.json')}
    done = {row['replaces']: row for result in results.values() for state in result['states'] for row in state['rows']}
    passed = {path.stem.rpartition('-')[0] for path, result in results.items() if 'error' not in result}  # Named after the old result.
    found, missing = {}, []
    for path, row in rows:
        name = Path(row['saved']).name
        if name not in done and row['kind'] in UNCHANGED:
            found[name] = dict(kept=row['kind'])
        elif name not in done and any(path.name in stem for stem in passed):
            found[name] = dict(kept='the hand is moving')  # continue_commands.py --standing-only
        elif name not in done:
            missing.append(name)
        elif done[name].get('saved'):
            found[name] = dict(new=Path(done[name]['saved']).name)
        else:
            found[name] = dict(none=done[name].get('left_out') or str(done[name]['why']))
    return found, missing


def main():
    old, new = map(Path, sys.argv[1:3])
    found, missing = replacements(old, new)
    (new / 'replacements.json').write_text(json.dumps(found, indent=1) + '\n')
    counts = Counter(next(iter(entry)) for entry in found.values())
    print(f"{old.name}: {len(found) + len(missing)} old, kept {counts['kept']}, new {counts['new']}, none {counts['none']}, not done {len(missing)}")
    print('  none:', dict(Counter(entry['none'][:60] for entry in found.values() if 'none' in entry).most_common(8)))


if __name__ == '__main__':
    sys.exit(main())
