"""Puts a helper's section with its videos on the review page, as the first one; the index before is kept. usage: add_section.py NAME"""
import json
import os
from pathlib import Path
import shutil
import sys
import time

name = sys.argv[1]
source, page = Path(os.environ['LEGO_PLANNER']) / 'review' / name, Path(os.environ['LEGO_ROOT']) / 'review'
index, section = json.loads((page / 'index.json').read_text()), json.loads((source / 'section.json').read_text())
known = index['sections'][0]
assert set(section) <= set(known) | {'heading', 'text', 'videos'}, (list(section), list(known))
index['sections'] = [s for s in index['sections'] if s.get('heading') != section['heading']]
(page / name).mkdir(exist_ok=True)
for video in section['videos']:
    assert video['path'].split('/')[0] == name and (source / Path(video['path']).name).is_file(), video['path']
    shutil.copyfile(source / Path(video['path']).name, page / video['path'])
    (page / video['path']).chmod(0o644)
(page / name).chmod(0o755)
shutil.copyfile(page / 'index.json', page / f"index-before-{time.strftime('%Y%m%d-%H%M')}.json")
index['sections'].insert(0, section)
part = page / '.index.part'
part.write_text(json.dumps(index, indent=1, ensure_ascii=False))
part.chmod(0o644)
part.replace(page / 'index.json')
print([s.get('heading') for s in index['sections']], sum((page / v['path']).stat().st_size for v in section['videos']) // 10 ** 6, 'MB')
