"""Byte-preserving, read-only indexed episode containers with shared blobs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading

from so101.collection_sources import collection_sources


FORMAT_VERSION = 2


class EpisodeNotAdmitted(ValueError):
    """A training source lacks a positive training-admission receipt."""


def require_training_admission(sources) -> None:
    """Refuse episodes whose sibling ``admission.json`` withholds training admission.

    Pile grasp-window episodes (``pair_id`` ``window:*``) must carry a receipt; other
    simulation episodes predate admission receipts and pass unless one withholds admission.
    """
    for source in sources:
        episode = Path(source)
        receipt = episode.parent / "admission.json"
        if receipt.is_file():
            admission = json.loads(receipt.read_text())
            if admission.get("training_admission") is not True:
                raise EpisodeNotAdmitted(
                    f"Episode not admitted to training: {source} "
                    f"({admission.get('withdrawal_reason', 'training_admission is not true')})")
            continue
        metadata = episode / "episode.json"
        if (metadata.is_file()
                and str(json.loads(metadata.read_text()).get("pair_id", "")).startswith("window:")):
            raise EpisodeNotAdmitted(f"Pile SFT episode has no admission receipt: {source}")


class EpisodeStorage:
    def __init__(self, path: Path):
        self.path = path.resolve()
        self._local = threading.local()
        self.format_version = self.connection.execute("PRAGMA user_version").fetchone()[0]
        if self.format_version not in (1, FORMAT_VERSION):
            self.close()
            raise ValueError(f"Unsupported episode storage version: {path}")
        self.catalog = json.loads(self.connection.execute(
            "SELECT content FROM catalog"
        ).fetchone()[0])

    @property
    def connection(self) -> sqlite3.Connection:
        if getattr(self._local, "pid", None) != os.getpid():
            self._local.connection = sqlite3.connect(
                self.path.as_uri() + "?mode=ro&immutable=1", uri=True
            )
            self._local.connection.execute("PRAGMA cache_size=-16384")
            self._local.pid = os.getpid()
        return self._local.connection

    def __getstate__(self) -> dict:
        return {"path": self.path}

    def __setstate__(self, state: dict) -> None:
        self.__init__(state["path"])

    def read(self, source: Path, relative: str) -> bytes:
        row = self.connection.execute(
            "SELECT content FROM files WHERE source=? AND name=?",
            (str(source), relative),
        ).fetchone()
        if row is None:
            raise FileNotFoundError(f"{source}/{relative} in {self.path}")
        return row[0]

    def verify(self) -> dict[str, int]:
        if self.connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError(f"Corrupt episode container: {self.path}")
        if self.format_version == 2:
            if self.connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise ValueError(f"Missing episode content blob: {self.path}")
            for content, digest in self.connection.execute("SELECT content,sha256 FROM blobs"):
                if hashlib.sha256(content).hexdigest() != digest:
                    raise ValueError(f"Content checksum mismatch: blob {digest}")
            count, size = self.connection.execute(
                "SELECT COUNT(*),COALESCE(SUM(length(content)),0) FROM files"
            ).fetchone()
            return {"files": count, "bytes": size}
        count = size = 0
        for source, name, content, digest in self.connection.execute(
            "SELECT source,name,content,sha256 FROM files ORDER BY source,name"
        ):
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Content checksum mismatch: {source}/{name}")
            count += 1
            size += len(content)
        return {"files": count, "bytes": size}

    def verify_sources(self, collection: Path) -> None:
        catalog_bytes = self.connection.execute("SELECT content FROM catalog").fetchone()[0]
        if (collection / "collection.json").read_bytes() != catalog_bytes:
            raise ValueError("Catalog differs from original")
        for key, source in zip(self.catalog["successful_episodes"],
                               collection_sources(collection, self.catalog)):
            expected = {
                row[0] for row in self.connection.execute(
                    "SELECT name FROM files WHERE source=?", (str(Path(key)),)
                )
            }
            actual = set()
            for file in Path(source).rglob("*"):
                if file.is_symlink():
                    raise ValueError(f"Symlink in episode: {file}")
                if file.is_file():
                    relative = file.relative_to(source).as_posix()
                    actual.add(relative)
                    if file.read_bytes() != self.read(Path(key), relative):
                        raise ValueError(f"Original differs: {file}")
            if actual != expected:
                raise ValueError(f"Original file population differs: {source}")

    def close(self) -> None:
        self.connection.close()
        del self._local.connection
        del self._local.pid

    def __enter__(self) -> EpisodeStorage:
        return self

    def __exit__(self, *args) -> None:
        self.close()


def consolidate(collection: Path, destination: Path) -> dict[str, int]:
    """Publish a new container exclusively, after rereading all stored bytes."""
    if destination.exists():
        raise FileExistsError(destination)
    catalog_bytes = (collection / "collection.json").read_bytes()
    catalog = json.loads(catalog_bytes)
    if catalog.get("status", "complete") != "complete":
        raise ValueError(f"Simulation dataset is not complete: {collection}")
    keys = catalog["successful_episodes"]
    if not keys or len({str(Path(source)) for source in keys}) != len(keys):
        raise ValueError("Catalog must contain distinct successful episodes")
    sources = collection_sources(collection, catalog)
    require_training_admission(sources)
    for source in sources:
        if destination.resolve().is_relative_to(Path(source).resolve()):
            raise ValueError("Destination must be outside original episode directories")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".episode-storage-", dir=destination.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        with sqlite3.connect(temporary) as connection:
            connection.executescript("""
                PRAGMA journal_mode=DELETE;
                PRAGMA foreign_keys=ON;
                CREATE TABLE catalog(content BLOB NOT NULL);
                CREATE TABLE blobs(
                    sha256 TEXT PRIMARY KEY NOT NULL, content BLOB NOT NULL
                );
                CREATE TABLE file_entries(
                    source TEXT NOT NULL, name TEXT NOT NULL,
                    sha256 TEXT NOT NULL REFERENCES blobs(sha256),
                    PRIMARY KEY(source,name)
                );
                CREATE VIEW files AS
                    SELECT source,name,content,file_entries.sha256 AS sha256
                    FROM file_entries JOIN blobs USING(sha256);
            """)
            connection.execute(f"PRAGMA user_version={FORMAT_VERSION}")
            connection.execute("INSERT INTO catalog VALUES (?)", (catalog_bytes,))
            for key, source_name in zip(keys, sources):
                source = Path(source_name)
                if source.is_symlink():
                    raise ValueError(f"Symlink episode directory: {source}")
                metadata = (source / "episode.json").read_bytes()
                rows = (source / "frames.jsonl").read_bytes()
                json.loads(metadata)
                for line in rows.splitlines():
                    image = Path(json.loads(line)["image"])
                    if image.is_absolute() or ".." in image.parts:
                        raise ValueError(f"Unsafe image path: {image}")
                    if not (source / image).is_file():
                        raise FileNotFoundError(source / image)
                for file in sorted(source.rglob("*")):
                    if file.is_symlink():
                        raise ValueError(f"Symlink in episode: {file}")
                    if not file.is_file():
                        continue
                    content = file.read_bytes()
                    if file.name == "episode.json" and file.parent == source and content != metadata:
                        raise ValueError(f"Episode changed during migration: {source}")
                    if file.name == "frames.jsonl" and file.parent == source and content != rows:
                        raise ValueError(f"Frames changed during migration: {source}")
                    digest = hashlib.sha256(content).hexdigest()
                    existing = connection.execute(
                        "SELECT content FROM blobs WHERE sha256=?", (digest,)
                    ).fetchone()
                    if existing is None:
                        connection.execute("INSERT INTO blobs VALUES (?,?)", (digest, content))
                    elif existing[0] != content:
                        raise ValueError(f"Content hash collision: {file}")
                    connection.execute("INSERT INTO file_entries VALUES (?,?,?)", (
                        str(Path(key)), file.relative_to(source).as_posix(), digest,
                    ))
        with EpisodeStorage(temporary) as storage:
            result = storage.verify()
            storage.verify_sources(collection)
        if (collection / "collection.json").read_bytes() != catalog_bytes:
            raise ValueError("Catalog changed during migration")
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.link(temporary, destination)
        directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return {**result, "episodes": len(sources), "container_bytes": destination.stat().st_size}
    finally:
        temporary.unlink(missing_ok=True)
