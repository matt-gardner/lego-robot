"""taken.py   Writes /tmp/audit/taken-pieces.txt: 'pile piece' of everything that is a lesson or a loop task already, for play_places.py --far (TAKEN=that file), which then asks for other pieces."""
import json
from pathlib import Path
L = Path('/mnt/data/lego-planner-takeover/loop')
out = {(r['trajectory'].split('/')[0], r['target']) for p in L.glob('answered*.jsonl') for r in map(json.loads, p.read_text().splitlines()) if r.get('target') is not None}
out |= {(r['trajectory'].split('/')[0], r['target']) for p in (L / 'tasks').glob('*.json') for r in json.loads(p.read_text())}
Path('/tmp/audit/taken-pieces.txt').write_text(''.join(f'{pile} {piece}\n' for pile, piece in sorted(out)))
print(len(out), 'pieces taken')
