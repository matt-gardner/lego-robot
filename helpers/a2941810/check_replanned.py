"""Does the loader accept an EVALUATION-ONLY folder of re-planned held-out recordings? usage: check_replanned.py FOLDER VIEW-NAME; CPU, makes only an evaluation view, which no trainer opens."""
import json
import os
from pathlib import Path
import sys

ROOT, HERE = Path(os.environ['LEGO_ROOT']), Path(__file__).parent
sys.path[:0] = [str(ROOT / 'outputs/scratch-a2941810/code-mask/src')]
from so101.corrections import EVALUATION, open_main, publish_corrections

folder, own = Path(sys.argv[1]).resolve(), ROOT / 'data/corrections' / sys.argv[2]
assert 'EVALUATION-ONLY' in folder.name and 'EVALUATION-ONLY' in own.name
for one in sorted(folder.glob('trajectories/pile_*/traj_*')):
    link = own / 'trajectories' / one.parent.name / one.name
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(one)
main = open_main(ROOT / 'data')
view, skipped = publish_corrections(own, main, evaluation=True)
report = view.report
print('view', view.revision, 'use', report['use'], report['use'] == EVALUATION)
print('accepted', len(report['corrections']), 'windows', sum(len(s['offsets']) for s in report['segments'].values()), 'jumping', report['jumping_windows'])
print('left out', skipped)
print('decision frames', sorted({c['decision_frame'] for c in report['corrections'].values()}))
names = json.loads((folder / 'old-to-new.json').read_text())['new']
held = {s['trajectory'] for k, s in main.report['segments'].items() if k in set(main.report['validation_segments'])}
print('old ones', len(names), 'of them held out in the ordinary view', len(held & set(names)), '| new ones accepted', len({r['trajectory'] for r in report['recordings'].values()} & set(names.values())))
