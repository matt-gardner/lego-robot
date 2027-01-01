"""Seconds from where each task's recording sets out to what counts (rl_tasks.length). Writes outputs/rl-sft-2/rest-seconds.json; run again when tasks are added: rest_seconds.py LIST.
Two keys per task: the recording's ID and the task's name (the attempts' `start` up to its first _). Some recordings serve two tasks, there only the name is exact."""
import json, os, sys
from pathlib import Path

sys.path.insert(0, os.environ['CODES'] + '/code-closing/src')
from rl_tasks import length
from so101.trajectory_data import load_trajectory

out = Path(os.environ['LEGO_ROOT']) / 'outputs/rl-sft-2/rest-seconds.json'
known, found = json.loads(out.read_text()), {}
for row in json.loads(Path(sys.argv[1]).read_text()):
    seconds = length(load_trajectory(Path(os.environ['LEGO_PLANNER']) / row['recordings'] / 'trajectories' / row['trajectory']), row)
    found.setdefault(row['recording_id'], seconds)
    found[row['name']] = seconds
part = out.with_suffix('.part')
part.write_text(json.dumps({**known, **found}, indent=0))
os.replace(part, out)
print('written', len({**known, **found}), 'changed', sum(k in known and abs(known[k] - v) > .05 for k, v in found.items()), 'range', min(found.values()), max(found.values()))
