"""The only reader for published settled piles.

A pile is ``pile.json`` plus one shared catalog version. Consumers receive
decoded parts, rest poses and walls; they never open part files themselves.
"""
from dataclasses import dataclass
from functools import cached_property, lru_cache
import json
import math
from pathlib import Path

import numpy as np

from so101.pile_catalog import digest, part_reader


@dataclass(frozen=True)
class Pile:
    path: Path
    sha256: str
    doc: dict
    part_ids: tuple
    part_bytes: tuple
    poses: np.ndarray  # [N, 7], xyz metres and wxyz, at rest

    @cached_property
    def parts(self):
        """Catalog definition of each body, in body order."""
        decoded = {pid: json.loads(raw) for pid, raw in zip(self.part_ids, self.part_bytes)}
        return [decoded[pid] for pid in self.part_ids]

    @cached_property
    def static_boxes(self):
        return static_boxes(self.doc)


def load_pile(path, *, store=None):
    """Load a pile directory or its ``pile.json``."""
    path = Path(path).absolute()
    if path.is_dir():
        path = path / 'pile.json'
    stat = path.stat()
    return _load(path, (stat.st_ino, stat.st_size, stat.st_mtime_ns), store)


@lru_cache(maxsize=16)
def _load(path, _stamp, store):
    body = path.read_bytes()
    doc = json.loads(body)
    read = part_reader(path, doc, store=store)
    ids, raws, poses, seen = [], [], [], {}
    for row, pose in zip(doc['plan'], doc['final_poses_xyzwxyz'], strict=True):
        pid = row['part_id']
        if len(pose) != 7 or not all(math.isfinite(x) for x in pose) or not math.isclose(
            math.hypot(*pose[3:]), 1., abs_tol=1e-8
        ):
            raise ValueError(f'invalid settled pose for {pid}')
        if pid not in seen:
            raw = read(pid)
            seen[pid] = raw, digest(raw)
        raw, checksum = seen[pid]
        if row.get('manifest_sha256', checksum) != checksum:
            raise ValueError(f'pile manifest hash mismatch for {pid}')
        ids.append(pid)
        raws.append(raw)
        poses.append(pose)
    if not ids:
        raise ValueError('empty settled pile')
    poses = np.asarray(poses, dtype=float)
    poses.flags.writeable = False
    return Pile(path, digest(body), doc, tuple(ids), tuple(raws), poses)


@lru_cache(maxsize=2)
def _by_hash(root, _stamp):
    return {digest(path.read_bytes()): path for path in sorted(root.glob('pile_*/pile.json'), reverse=True)}


def find_pile(root, checksum):
    """Open the published pile with this exact ``pile.json`` hash."""
    root = Path(root)
    path = _by_hash(root, root.stat().st_mtime_ns).get(checksum)
    if path is None:
        raise ValueError(f'pile is not published: {checksum}')
    return load_pile(path)


def static_boxes(pile):
    rim = (pile.get('scene') or {}).get('rim') or {}
    geometry = pile.get('static_geometry')
    if geometry is None:
        geometry = [{'type': 'box', 'pos': c, 'half_size': h, 'quat': [1., 0., 0., 0.]}
                    for c, h in rim.get('boxes', [])]
    friction = rim.get('friction', 'table material (engine default)')
    if friction == 'table material (engine default)':
        friction = None
    elif not isinstance(friction, (int, float)) or not math.isfinite(friction) or friction < 0:
        raise ValueError('invalid static box friction')
    boxes = []
    for s in geometry:
        if s['type'] != 'box':
            raise ValueError(f'unsupported pile static geometry: {s["type"]}')
        c, h, q = (s[k] for k in ('pos', 'half_size', 'quat'))
        if [len(c), len(h), len(q)] != [3, 3, 4] or not all(math.isfinite(x) for x in (*c, *h, *q)) or min(h) <= 0:
            raise ValueError('invalid pile static box')
        boxes.append((c, h, q, friction))
    return boxes


def cold_world(path, *, store=None):
    from legophys import World  # Optional native simulator dependency.

    pile = load_pile(path, store=store)
    pose = pile.poses[0].tolist()
    world = World.from_catalog_part(pile.part_bytes[0].decode(), xyz=pose[:3], wxyz=pose[3:])
    for c, h, q, friction in pile.static_boxes:
        if friction is None:
            world.add_static_box(c, h, q)
        else:
            world.add_static_box(c, h, q, friction)
    for pose, raw in zip(pile.poses[1:].tolist(), pile.part_bytes[1:]):
        world.add_catalog_part(raw.decode(), pose[:3], pose[3:])
    if world.dt != pile.doc.get('dt_s', 0.002):
        raise ValueError('pile timestep does not match runtime')
    return world
