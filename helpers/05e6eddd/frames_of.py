"""frames_of.py WORK   {trajectory name: {seen, start, closes}} of every GRASP of other-commands/WORK into WORK/frames.json, by 21f1f7ff's own measure (turned_blind.study, 150 pixels; checkout lego-rc6loop). Goes on where it stopped."""
import json, os, sys
from pathlib import Path
C = Path('/workspace/lego-rc6loop')
os.chdir(C); sys.path[:0] = [str(C / 'experiments/planner_takeover'), str(C / 'scripts'), str(C / 'src')]
import turned_blind, place_error
W = Path('/mnt/data/lego-planner-takeover/other-commands') / sys.argv[1]
place_error.begin(Path('/mnt/data/lego-planner-takeover/data'))
out = W / 'frames.json'; frames = json.loads(out.read_text()) if out.exists() else {}
for path in sorted((W / 'trajectories').glob('*/traj_*/trajectory.json')):
    if path.parent.name in frames or json.loads(path.read_text())['command']['phrase'] != 'grasp': continue
    row = turned_blind.study(dict(folder=str(path.parent)))
    frames[path.parent.name] = dict(seen=row.get('seen150'), start=row['start'], closes=row['closes'])
    print(path.parent.name, frames[path.parent.name], round(row.get('turn') or 0), flush=True)
    out.write_text(json.dumps(frames, indent=1))
