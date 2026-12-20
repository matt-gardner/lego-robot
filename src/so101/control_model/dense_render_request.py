"""CPU-side admission for the signed-v3 renderer. Only the current segment is cached."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from .dense_tape import sha

CATALOG = '/Library/MgardnerWeb/private/data/lego-robot-data/outputs/original-entity-real-signed-v3-20261219-a/collection/collection.json'
CATALOG_SHA = '7d5f72721a7deeb97b8b7f1b5dc547ab3a1c0714f22e01c170e2abd5c36564e4'


def local(path):
    p = Path(path)
    prefix = Path('/Library/MgardnerWeb/private/data/lego-robot-data')
    if not p.exists() and p.is_relative_to(prefix):
        p = Path('/mnt/dockyard/lego-robot-data') / p.relative_to(prefix)
    return p.resolve(strict=True)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def stamp(path):
    s = path.stat()
    return str(path), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@lru_cache(maxsize=12)
def file_digest(stamped):
    return sha(stamped[0])


class Admission:
    def __init__(self, catalog):
        path = local(catalog)
        if sha(path) != CATALOG_SHA:
            from .rolling_native_admission import admit
            if path.name != 'collection.json': raise ValueError('not a catalog')
            admit(path.parent, full=False)  # receipts and frozen evaluation anchor; request pins raw SHA again
        c = json.loads(path.read_text())
        self.train = {local(s): s for s in c['train_segments']}
        self.recs = c['recordings']
        self.starts = c['simulated_amodal_segments']
        self.segment = None

    def check(self, req):
        src = local(req['source'])
        if src not in self.train:
            raise ValueError('not a signed-v3 training segment')
        name = self.train[src]
        if src != self.segment:
            self.md = json.loads((src/'episode.json').read_text())
            rows = src/'frames.jsonl'
            if sha(rows) != self.md['frames_sha256']:
                raise ValueError('staged frame table SHA mismatch')
            self.rows = [json.loads(line) for line in rows.read_text().splitlines()]
            self.segment = src
        md = self.md
        rec = self.recs[md['recording_id']]
        if (any(req['episode'][k] != md[k] for k in ('recording_id','recording_sha256','target','task','dense_recording','frames_sha256'))
                or name not in rec['segments'] or rec['pile_sha256'] != req['pile_sha256']
                or rec['recording_sha256'] != md['recording_sha256'] or rec['command'] != md['task']):
            raise ValueError('segment, pile or recording identity mismatch')
        i = req['offset']
        if type(i) is not int or i not in self.starts[name]['eligible_offsets']:
            raise ValueError('ineligible signed-v3 offset')
        window = self.rows[i:i+51]
        if (len(window) != 51 or [r['tick'] for r in window] != req['ticks']
                or [r['source_frame'] for r in window] != req['frames']
                or any(r['command_roles'] != req['roles'] for r in window)):
            raise ValueError('frame/tick/role request differs from signed segment')
        return src, md, [dict(tick=r['tick'], source_frame=r['source_frame'], command_roles=list(r['command_roles'])) for r in window]


def topology(pack, resources):
    parts = [json.loads(t) for t in json.loads(pack['texts'].item())]
    return parts, digest(([ (p['part_id'],p['frame']) for p in parts ], [r[1] for r in json.loads(pack['rim'].item())], resources))
