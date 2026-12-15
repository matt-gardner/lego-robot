"""Canonical pile/task files; the dashboard is a read-only projection of these files."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
from typing import BinaryIO

MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_IMAGE_BYTES = 8 * 1024 * 1024
PILE_NAME = re.compile(r"pile_[0-9]{4,}")
TASK_NAME = re.compile(r"task_[0-9]{3,}\.json")
CLIENT_TASK_FIELDS = (
    "id", "task", "bucket", "bucket_id", "source", "tags", "feasibility",
    "measurement_status", "measurement_scope", "dataset_snapshot_id", "problem_index",
)


def contained(root: Path, path: Path) -> Path:
    current = root
    if root.is_symlink():
        raise ValueError("Canonical data root must not be a symlink")
    for component in path.relative_to(root).parts:
        current = current / component
        if current.is_symlink():
            raise ValueError("Canonical data path contains a symlink")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Canonical data path escapes its root or is a symlink")
    return path


def read_json(path: Path) -> dict:
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > MAX_JSON_BYTES:
            raise ValueError("Canonical JSON file exceeds byte limit")
        body = stream.read(size + 1)
    if len(body) != size:
        raise ValueError("Canonical JSON file changed size during read")
    value = json.loads(body)
    if not isinstance(value, dict):
        raise ValueError("Canonical JSON record must be an object")
    return value


def empty_pile_metadata() -> dict:
    """Metadata for a data root that has no published canonical piles."""
    return {
        "schema_version": 1, "buckets": [], "distance_pilots": [],
        "calibration": {"groups": [], "protocol": {}, "complete": False,
                        "qualification_status": "unmeasured"},
        "manifest": {"datasets": []},
    }


def read_pile_metadata(root: Path) -> dict:
    """Read piles/metadata.json; a root with no piles at all is an empty inventory."""
    path = contained(root, root / "piles" / "metadata.json")
    if not path.exists() and not path.is_symlink():
        if any(_piles(root)):
            raise FileNotFoundError("Canonical piles exist without metadata.json")
        return empty_pile_metadata()
    metadata = read_json(path)
    if metadata["schema_version"] != 1:
        raise ValueError("Unsupported canonical pile schema")
    return metadata


def _piles(root: Path):
    directory = root / "piles"
    if (directory / ".incomplete").exists():
        raise ValueError("Canonical pile import is incomplete")
    if not directory.exists() and not directory.is_symlink():
        return
    for path in sorted(directory.iterdir()):
        if PILE_NAME.fullmatch(path.name):
            contained(root, path)
            if not path.is_dir():
                raise ValueError("Canonical pile entry must be a directory")
            yield path


def _client_pile(directory: Path, pile: dict) -> dict:
    result = {
        "id": directory.name, "scene_id": pile["scene_id"], "tags": pile["tags"],
        "status": pile["qualification"], "image_kind": "admitted-pile-camera",
        "initial_images": [], **pile.get("piece_coordinates", {}),
    }
    image = pile.get("rendered")
    if image is not None:
        result["initial_images"] = [{**image, "path": "rendered.png"}]
    return result


def write_current_response(root: Path, output: BinaryIO) -> None:
    """Stream task records into one response without retaining a decoded population."""
    metadata = read_pile_metadata(root)
    directories = list(_piles(root))
    fingerprint = hashlib.sha256()
    piles = []

    def emit(value):
        output.write(json.dumps(value, separators=(",", ":"), allow_nan=False).encode())

    output.write(b'{"problems":{"problems":[')
    first = True
    identities = set()
    for directory in directories:
        pile_path = contained(root, directory / "pile.json")
        before = pile_path.stat()
        pile = read_json(pile_path)
        if pile["id"] != directory.name:
            raise ValueError("Pile identity differs from directory")
        piles.append(_client_pile(directory, pile))
        fingerprint.update(pile_path.read_bytes())
        for path in sorted((directory / "tasks").iterdir()):
            if not TASK_NAME.fullmatch(path.name):
                continue
            contained(root, path)
            stat = path.stat()
            fingerprint.update(f"{directory.name}/{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
            task = read_json(path)
            if task["schema_version"] != 1:
                raise ValueError("Unsupported canonical task schema")
            if task["id"] in identities:
                raise ValueError("Duplicate canonical task identity")
            identities.add(task["id"])
            record = {key: task[key] for key in CLIENT_TASK_FIELDS if key in task}
            record["initial_images"] = []
            if not first:
                output.write(b",")
            emit(record)
            first = False
        after = pile_path.stat()
        if (before.st_ino, before.st_mtime_ns) != (after.st_ino, after.st_mtime_ns):
            raise ValueError("Pile metadata changed during read")
    output.write(b'],"buckets":')
    emit(metadata["buckets"])
    output.write(b'},"admitted_piles":')
    emit(piles)
    output.write(b',"calibration":')
    emit(metadata["calibration"])
    output.write(b',"distance_pilots":')
    emit(metadata["distance_pilots"])
    manifest = metadata["manifest"]
    fingerprint.update(json.dumps(metadata, sort_keys=True).encode())
    manifest["snapshot_id"] = fingerprint.hexdigest()
    output.write(b',"manifest":')
    emit(manifest)
    output.write(b"}")


def current_response(root: Path) -> bytes:
    output = io.BytesIO()
    write_current_response(root, output)
    return output.getvalue()


def current_inventory(root: Path) -> dict:
    return json.loads(current_response(root))


def _fields(record: dict, names: tuple[str, ...]) -> dict:
    return {name: record[name] for name in names if name in record}


def _summary_manifest(manifest: dict, snapshot_id: str) -> dict:
    progress_fields = (
        "phase", "reference_accepted", "reference_attempts",
        "policy_calibration_status", "policy_rollouts",
    )
    result = {"snapshot_id": snapshot_id}
    if "progress" in manifest:
        progress = manifest["progress"]
        result["progress"] = None if progress is None else _fields(progress, progress_fields)
    if "datasets" in manifest:
        datasets = []
        for dataset in manifest["datasets"]:
            summary = _fields(dataset, ("label", "dataset_id", "measurement_status"))
            if "progress" in dataset:
                progress = dataset["progress"]
                summary["progress"] = None if progress is None else _fields(progress, progress_fields)
            if "protocol" in dataset:
                protocol = dataset["protocol"]
                summary["protocol"] = None if protocol is None else _fields(protocol, ("horizon", "measurement_scope"))
            datasets.append(summary)
        result["datasets"] = datasets
    if "measurement_scopes" in manifest:
        result["measurement_scopes"] = {
            key: _fields(scope, ("label", "policy_rollouts", "status"))
            for key, scope in manifest["measurement_scopes"].items()
        }
    return result


def current_publication_detail(root: Path) -> bytes:
    metadata = read_pile_metadata(root)
    return json.dumps(metadata, separators=(",", ":"), allow_nan=False).encode()


def current_summary(root: Path, search: str = "") -> bytes:
    """Project tasks into pile/task counts; never retain the decoded task population."""
    metadata = read_pile_metadata(root)
    fingerprint = hashlib.sha256()
    identities = set()
    rows = {}
    piles = []
    groups = metadata["calibration"]["groups"]
    by_problem = {}
    by_source = {}
    for group in groups:
        if group.get("problem_id"):
            by_problem.setdefault(group["problem_id"], []).append(group)
        else:
            source = group.get("source")
            path = source.get("path") if isinstance(source, dict) else source
            bucket = group.get("bucket_id")
            key = (group.get("bucket") if bucket is None else bucket, group.get("task"),
                   path, group.get("problem_index"))
            by_source.setdefault(key, []).append(group)
    query = search.lower()
    for directory in _piles(root):
        pile_path = contained(root, directory / "pile.json")
        before = pile_path.stat()
        pile = read_json(pile_path)
        if pile["id"] != directory.name:
            raise ValueError("Pile identity differs from directory")
        client = _client_pile(directory, pile)
        fingerprint.update(pile_path.read_bytes())
        if not query or query in json.dumps(client, separators=(",", ":"), ensure_ascii=False).lower():
            summary = _fields(client, ("id", "scene_id", "status", "image_kind"))
            summary["tags"] = _fields(client["tags"], ("piece_count",))
            summary["initial_images"] = [
                _fields(image, ("sha256", "renderer", "backend"))
                for image in client["initial_images"]
            ]
            summary["piece_count"] = len(client.get("pieces", []))
            summary["detail_available"] = True
            piles.append(summary)
        for path in sorted((directory / "tasks").iterdir()):
            if not TASK_NAME.fullmatch(path.name):
                continue
            contained(root, path)
            stat = path.stat()
            fingerprint.update(f"{directory.name}/{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
            task = read_json(path)
            if task["schema_version"] != 1:
                raise ValueError("Unsupported canonical task schema")
            if task["id"] in identities:
                raise ValueError("Duplicate canonical task identity")
            identities.add(task["id"])
            record = {key: task[key] for key in CLIENT_TASK_FIELDS if key in task}
            record["initial_images"] = []
            source = task.get("source") or {}
            if isinstance(source, dict) and source.get("kind") == "legacy":
                continue
            if query and query not in json.dumps(record, separators=(",", ":"), ensure_ascii=False).lower():
                continue
            scene_id = source.get("scene_id") if isinstance(source, dict) else None
            scene_id = scene_id or task.get("pile_id") or task.get("scene_id") or task["id"]
            key = (task["bucket"], scene_id, task["task"])
            if key not in rows:
                scene = task.get("tags", {}).get("scene") or {}
                scene_summary = _fields(scene, (
                    "piece_count", "unique_piece_count", "unique_color_count", "color_counts",
                ))
                if "view_obstructions" in scene:
                    obstruction = scene["view_obstructions"]
                    scene_summary["view_obstructions"] = None if obstruction is None else _fields(obstruction, ("count",))
                rows[key] = {
                    "id": task["id"], "bucket": task["bucket"], "task": task["task"],
                    "source": {"scene_id": scene_id},
                    "tags": {"scene": scene_summary},
                    "problem_count": 0, "measured_problem_count": 0, "groups": [],
                }
            row = rows[key]
            row["problem_count"] += 1
            source_path = source.get("path") if isinstance(source, dict) else source
            matching = by_problem.get(task["id"], []) + by_source.get(
                (task["bucket"], task["task"], source_path, task.get("problem_index")), [])
            valid = []
            for group in matching:
                n = group.get("attempts", len(group.get("trajectories", [])))
                successes = group.get("successes")
                assistance = group.get("assistance")
                if (type(n) is int and n > 0 and type(successes) is int
                        and 0 <= successes <= n and type(assistance) in (int, float)
                        and assistance == assistance and abs(assistance) != float("inf")):
                    valid.append({"attempts": n, "successes": successes, "assistance": assistance})
            row["measured_problem_count"] += bool(valid)
            row["groups"].extend(valid)
        after = pile_path.stat()
        if (before.st_ino, before.st_mtime_ns) != (after.st_ino, after.st_mtime_ns):
            raise ValueError("Pile metadata changed during read")
    fingerprint.update(json.dumps(metadata, sort_keys=True).encode())
    manifest = _summary_manifest(metadata["manifest"], fingerprint.hexdigest())
    buckets = []
    for bucket in metadata["buckets"]:
        summary = _fields(bucket, ("id", "label"))
        if "tasks" in bucket:
            summary["tasks"] = [_fields(task, ("task",)) for task in bucket["tasks"]]
        buckets.append(summary)
    result = {
        "view": "summary", "problems": {"problems": list(rows.values()), "buckets": buckets},
        "admitted_piles": piles,
        "calibration": {**_fields(metadata["calibration"], ("qualification_status", "complete")), "groups": []},
        "distance_pilots": {"count": len(metadata["distance_pilots"]), "detail_available": True},
        "manifest": manifest,
    }
    return json.dumps(result, separators=(",", ":"), allow_nan=False).encode()


def current_pile_detail(root: Path, pile_id: str) -> bytes:
    if not PILE_NAME.fullmatch(pile_id):
        raise ValueError("Unknown canonical pile")
    directory = contained(root, root / "piles" / pile_id)
    pile = read_json(contained(root, directory / "pile.json"))
    if pile["id"] != pile_id:
        raise ValueError("Pile identity differs from directory")
    return json.dumps(_client_pile(directory, pile), separators=(",", ":"), allow_nan=False).encode()


def current_image(root: Path, pile_id: str, index: int) -> tuple[bytes, str]:
    if index != 0 or not PILE_NAME.fullmatch(pile_id):
        raise ValueError("Unknown canonical pile/image")
    directory = contained(root, root / "piles" / pile_id)
    pile = read_json(contained(root, directory / "pile.json"))
    image = pile.get("rendered")
    if image is None:
        raise ValueError("Pile image has not been rendered")
    path = contained(root, directory / "rendered.png")
    with path.open("rb") as stream:
        body = stream.read(MAX_IMAGE_BYTES + 1)
    if (len(body) > MAX_IMAGE_BYTES or not body.startswith(b"\x89PNG\r\n\x1a\n")
            or hashlib.sha256(body).hexdigest() != image["sha256"]):
        raise ValueError("Canonical pile image size, format or digest differs")
    return body, "image/png"
