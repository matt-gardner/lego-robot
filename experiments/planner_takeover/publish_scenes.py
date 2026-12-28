"""Publishes the recordings of a scenes list as one new set and points the list to it. usage: publish_scenes.py SCENES.json CORRECTIONS_DIR/SET OUT.json

SET must be new, or hold nothing that is not in the list. Every copy is compared byte by byte. The set's name in OUT.json is SET's.
"""
import filecmp
import json
from pathlib import Path
import shutil
import sys

source, target, out = map(Path, sys.argv[1:4])
report, listed = json.loads(source.read_text()), set()
for scene in report['scenes']:
    scene['set'] = target.name
    for entry in scene['recordings']:
        folder = Path(entry['folder'])
        there = target / 'trajectories' / folder.parent.name / folder.name
        listed.add(there)
        if not there.exists():
            partial = there.with_name(there.name + '.partial')
            shutil.rmtree(partial, ignore_errors=True)
            shutil.copytree(folder, partial)
            partial.rename(there)
        for name in ('trajectory.json', 'motion.npz'):
            assert filecmp.cmp(folder / name, there / name, shallow=False), there
        entry['folder'] = str(there)
extra = {path.parent for path in (target / 'trajectories').glob('*/*/trajectory.json')} - listed
assert not extra, f'{len(extra)} there but not listed'
count = dict(recordings=len(listed), scenes=len(report['scenes']), piles=len({scene['pile'] for scene in report['scenes']}), turned={kind: sum(scene['recordings'][0]['turned'] == kind for scene in report['scenes']) for kind in ('piece', 'hand')})
(target / 'COUNTS.json').write_text(json.dumps(dict(total=count, list=str(out)), indent=1))
partial = out.with_name(out.name + '.part')
partial.write_text(json.dumps(report, indent=0))
partial.rename(out)
print(count, target)
