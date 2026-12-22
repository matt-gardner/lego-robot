"""Small helpers for run receipts and other JSON that is not LEGO data."""
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    partial = path.with_suffix('.partial')
    partial.write_text(json.dumps(value, indent=2, allow_nan=False))
    partial.replace(path)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
