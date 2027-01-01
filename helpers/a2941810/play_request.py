"""A test request for play_worker.py from a message of the running RL server (only read, copied). usage: play_request.py OUT.npz"""
import io, json, os, sys, time
from pathlib import Path

import numpy as np
from play_worker import pack

rows = {r['name']: r for r in json.loads(Path('rl-starts-mixed.json').read_text())}
folder = Path(os.environ['LEGO_ROOT']) / 'data/collection-logs/episode-tests/rl-7-train'
starts = {}
end = time.time() + 90
while time.time() < end:
    for path in folder.glob('act-*.npz'):  # Which start an episode has is in the request that began it.
        try:
            info = json.loads(str(np.load(io.BytesIO(path.read_bytes()))['info']))
            if info.get('next'):
                starts[info['next']['episode']] = info['next']['start']
        except Exception:
            pass
    for path in folder.glob('seen-*.npz'):
        try:
            saved = np.load(io.BytesIO(path.read_bytes()))
            info = json.loads(str(saved['info']))
        except Exception:
            continue
        row = rows.get(starts.get(info.get('episode'), '').split('_')[0])
        if row and row['command'] == 'grasp' and row['name'].startswith('task-'):
            arrays = {k: saved[k] for k in saved.files if k != 'info'}
            print(row['name'], info.keys(), {k: v.shape for k, v in arrays.items()})
            Path(sys.argv[1]).write_bytes(pack(dict(id='test-1', kind='act', episode='test', first=True, model='best', pile=row['trajectory'].split('/')[0], recording=row['trajectory'],
                                                    command='grasp', target=row['target'], goal=None, frame=round(float(arrays['time_s'][-1]) * 30), seed=1), arrays))
            raise SystemExit
    time.sleep(.05)
raise SystemExit('none seen')
