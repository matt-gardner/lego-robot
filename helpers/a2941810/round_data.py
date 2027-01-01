"""One data folder for a round whose starts come from ordinary AND new recordings: other-commands/dagger-N/data, nothing but relative links, so that they hold in the containers too. Row field "recordings": data folder below the planner's folder; without it the ordinary one.
usage: round_data.py dagger-8 [STARTS.json]      Adds what is missing; then every start is loaded through the folder and its first moment found."""
import json
import os
from pathlib import Path
import sys

W, P = Path(__file__).parent, Path(os.environ['LEGO_PLANNER'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.policy_trial import start_tick
from so101.trajectory_data import load_trajectory

folder = P / 'other-commands' / sys.argv[1]
rows, out, made = json.loads((folder / (sys.argv[2] if len(sys.argv) > 2 else 'STARTS.json')).read_text()), folder / 'data', 0
barred = set(json.loads((W / 'barred-piles.json').read_text())['barred'])


def link(at, to):
    global made
    assert to.exists(), f'not there: {to}'
    if not at.is_symlink():
        at.parent.mkdir(parents=True, exist_ok=True)
        at.symlink_to(os.path.relpath(to, at.parent))
        made += 1
    assert at.exists() and not os.readlink(at).startswith('/'), at


out.mkdir(exist_ok=True)
for name in ('.rust-pile-flat-index.json', 'catalog', 'collection-logs', 'engine', 'piles', 'robot', 'sft'):  # As new-starts/data.
    link(out / name, P / 'data' / name)
for row in rows:
    pile = row['trajectory'].split('/')[0]
    assert pile not in barred, ('barred', row['name'])
    link(out / 'trajectories' / row['trajectory'], P / row.get('recordings', 'data') / 'trajectories' / row['trajectory'])
faults = []
for row in rows:
    t = load_trajectory(out / 'trajectories' / row['trajectory'])
    if t.doc['pile_id'] != row['trajectory'].split('/')[0] or t.command['target_index'] != row['target'] or not (out / 'piles' / t.doc['pile_id'] / 'pile.json').exists() or not (t.doc.get('engine') or {}).get('settings'):
        faults.append(row['name'])
    start_tick(t, **row['late'])
print(len(rows), 'starts, new links', made, '| new recordings', sum('recordings' in r for r in rows), '| faults', faults or 'none', '|', out)
sys.exit(bool(faults))
