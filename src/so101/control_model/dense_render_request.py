"""CPU-side admission of render requests against the pinned SFT view."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from so101.sft_view import SftView
from .files import sha


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def stamp(path):
    path = Path(path).resolve(strict=True)
    s = path.stat()
    return str(path), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@lru_cache(maxsize=12)
def file_digest(stamped):
    return sha(stamped[0])


class Admission:
    """Check each request against its segment. Only the current segment stays decoded."""

    def __init__(self, root, validation=False):
        self.view = SftView(root)
        self.allowed = set(self.view.report['segments' if validation else 'train_segments'])  # Training never renders held-out data.
        self.segment = None

    def check(self, req):
        key = req['source']
        if key not in self.allowed:
            raise ValueError('not a training segment')
        if key != self.segment:
            self.md, self.rows = self.view.segment(key)
            self.segment = key
        md, spec = self.md, self.view.report['segments'][key]
        recording = self.view.report['recordings'][md['recording_id']]
        if (any(req['episode'][k] != md[k] for k in ('recording_id', 'recording_sha256', 'target', 'task', 'dense_recording', 'frames_sha256'))
                or recording['pile_sha256'] != req['pile_sha256']):
            raise ValueError('segment, pile or recording identity mismatch')
        i = req['offset']
        if type(i) is not int or i not in spec['offsets']:
            raise ValueError('ineligible window offset')
        window = self.rows[i:i+51]
        if (len(window) != 51 or [r['tick'] for r in window] != req['ticks']
                or [r['source_frame'] for r in window] != req['frames']
                or any(r['command_roles'] != req['roles'] for r in window)):
            raise ValueError('frame/tick/role request differs from segment')
        trajectory = self.view.trajectory(spec['trajectory'])
        return key, md, [dict(tick=r['tick'], source_frame=r['source_frame'], command_roles=list(r['command_roles'])) for r in window], trajectory


def topology(parts, static_boxes, resources):
    """Identity of everything a scene bakes in at construction; poses can be rebound."""
    return digest(([(p['part_id'], p['frame']) for p in parts], [box[1] for box in static_boxes], resources))
