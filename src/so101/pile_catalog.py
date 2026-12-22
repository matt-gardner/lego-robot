"""Immutable Rust pile catalogs. A pile pins one ID, not one copy per seed."""

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile


_ID = re.compile(r"[0-9a-f]{64}\Z")
_PART = re.compile(r"[A-Za-z0-9_-]+\Z")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _manifest(parts):
    if not parts or any(not _PART.fullmatch(part) or not _ID.fullmatch(value)
                        for part, value in parts.items()):
        raise ValueError("invalid pile catalog part ID or SHA-256")
    return json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()


def catalog_id(parts):
    return digest(_manifest(parts))


def store_for(path, configured=None):
    if configured is not None:
        return Path(configured).resolve()
    if value := os.environ.get("LEGO_PILE_CATALOG_STORE"):
        return Path(value).resolve()
    for parent in (Path(path).resolve(), *Path(path).resolve().parents):
        catalog = parent / "data/catalog"
        if catalog.is_dir():
            return catalog.resolve() / "rust-pile-catalogs"
    raise ValueError("locate the shared catalog with --catalog-store or LEGO_PILE_CATALOG_STORE")


def _publish_file(destination, data):
    if destination.exists():
        if destination.read_bytes() != data:
            raise ValueError(f"immutable catalog object differs: {destination}")
        return
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(data)
        os.fchmod(stream.fileno(), 0o640)
    try:
        try:
            # Link instead of replace: another builder may already have published it.
            os.link(tmp, destination)
        except FileExistsError:
            if destination.read_bytes() != data:
                raise ValueError(f"immutable catalog object differs: {destination}")
    finally:
        tmp.unlink()


def publish_catalog(store, parts, read_part):
    """Publish one shared version, with one content-addressed object per byte sequence."""
    spec = _manifest(parts)
    key = digest(spec)
    store = Path(store)
    view = store / "versions" / key
    if view.exists():
        if (view / "manifest.json").read_bytes() != spec:
            raise ValueError(f"immutable catalog version differs: {view}")
        return key, view / "pieces"
    objects = store / "objects"
    objects.mkdir(parents=True, exist_ok=True)
    view.parent.mkdir(exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".catalog-", dir=view.parent))
    staging.chmod(0o770)
    try:
        (staging / "pieces").mkdir()
        for part, expected in sorted(parts.items()):
            data = read_part(part)
            if digest(data) != expected:
                raise ValueError(f"catalog bytes differ for {part}")
            obj = objects / (expected + ".json")
            _publish_file(obj, data)
            os.link(obj, staging / "pieces" / (part + ".json"))
        (staging / "manifest.json").write_bytes(spec)
        try:
            staging.rename(view)
        except OSError:
            if not view.is_dir() or (view / "manifest.json").read_bytes() != spec:
                raise
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return key, view / "pieces"


@lru_cache(maxsize=4)
def _flat_index(path, _stamp):
    return {row["pile"]: row["catalog_id"] for row in json.loads(path.read_bytes())["piles"]}


def part_reader(pile_json, pile, *, store=None):
    """Return ``read(part_id) -> bytes`` for the catalog version this pile pins.

    New piles carry ``catalog_id``. Older ones keep their recorded bytes, because
    trajectories pin that hash, and take the ID from the flat pile index.
    """
    path = Path(pile_json)
    key = pile.get("catalog_id")
    if key is None:
        index = path.parent.parent.parent / ".rust-pile-flat-index.json"
        if index.is_file():
            stat = index.stat()
            key = _flat_index(index, (stat.st_ino, stat.st_size, stat.st_mtime_ns)).get(path.parent.name)
    if not isinstance(key, str) or not _ID.fullmatch(key):
        raise ValueError(f"invalid pile catalog ID: {key!r}")
    root = store_for(path, store)
    spec = (root / "versions" / key / "manifest.json").read_bytes()
    if digest(spec) != key:
        raise ValueError(f"catalog manifest hash differs: {key}")
    parts = json.loads(spec)

    def read(part):
        if not _PART.fullmatch(part):
            raise ValueError(f"invalid part ID: {part!r}")
        h = parts[part]
        if not _ID.fullmatch(h):
            raise ValueError(f"invalid part digest: {h!r}")
        data = (root / "objects" / (h + ".json")).read_bytes()
        if digest(data) != h:
            raise ValueError(f"catalog bytes differ for {part}")
        return data

    return read
