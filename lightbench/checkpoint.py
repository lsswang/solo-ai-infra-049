"""Durable checkpoints: append-only decision journal + boundary snapshots.

Snapshots are only ever taken at *event boundaries*, so a resumed parser can
start fresh at the recorded byte offset — mid-frame parser state never needs
serializing.  Between two snapshots every confirmed decision also lives in the
append-only journal, which makes the trade-off explicit:

* dense snapshots (every few events) -> few bytes re-read after a drop, but
  high write/memory pressure with many concurrent accounts;
* sparse snapshots (only at selected boundaries) -> cheap steady state, but a
  longer raw segment must be re-scanned on resume.
"""

from __future__ import annotations

import json
import os
from typing import Iterator, Optional

from .exceptions import CheckpointError

_JOURNAL = "journal.jsonl"
_POINTER = "latest.json"


class CheckpointStore:
    """File-backed journal and atomic snapshots inside one directory."""

    def __init__(self, directory: str, *, fsync: bool = False) -> None:
        self.directory = directory
        os.makedirs(directory, exist_ok=True)
        self.journal_path = os.path.join(directory, _JOURNAL)
        self.pointer_path = os.path.join(directory, _POINTER)
        self.fsync = fsync
        self._fh = open(self.journal_path, "a+", encoding="utf-8")
        self._fh.seek(0)
        self.seq = sum(1 for line in self._fh if line.strip())
        self._fh.seek(0, os.SEEK_END)
        self.snapshot_count = 0
        self.snapshot_bytes = 0
        self.journal_bytes = os.path.getsize(self.journal_path)

    # ------------------------------------------------------------------ #
    # Journal
    # ------------------------------------------------------------------ #
    def append_journal(self, record: dict) -> int:
        record = dict(record)
        self.seq += 1
        record["seq"] = self.seq
        line = json.dumps(record, separators=(",", ":")) + "\n"
        self._fh.write(line)
        if self.fsync:
            self._fh.flush()
            os.fsync(self._fh.fileno())
        self.journal_bytes += len(line.encode("utf-8"))
        return self.seq

    def journal_records(self, after_seq: int = 0) -> Iterator[dict]:
        self._fh.flush()
        with open(self.journal_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("seq", 0) > after_seq:
                    yield rec

    def close(self) -> None:
        self._fh.close()

    # ------------------------------------------------------------------ #
    # Snapshots (atomic temp-file + rename, then atomic pointer swap)
    # ------------------------------------------------------------------ #
    def save_snapshot(self, payload: dict) -> str:
        # Keep only the latest snapshot on disk: older full images are
        # superseded and would otherwise multiply write volume without adding
        # recovery value (the append-only journal already holds history).
        old_pointer = None
        if os.path.exists(self.pointer_path):
            try:
                with open(self.pointer_path, "r", encoding="utf-8") as fh:
                    old_pointer = json.load(fh)
            except (OSError, json.JSONDecodeError):
                old_pointer = None

        name = f"snapshot-{payload['seq']}.json"
        path = os.path.join(self.directory, name)
        tmp = path + ".tmp"
        blob = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        with open(tmp, "wb") as fh:
            fh.write(blob)
            if self.fsync:
                fh.flush()
                os.fsync(fh.fileno())
        os.replace(tmp, path)
        pointer = {"snapshot": name, "seq": payload["seq"],
                   "offset": payload["offset"]}
        ptmp = self.pointer_path + ".tmp"
        with open(ptmp, "w", encoding="utf-8") as fh:
            json.dump(pointer, fh)
            if self.fsync:
                fh.flush()
                os.fsync(fh.fileno())
        os.replace(ptmp, self.pointer_path)

        if old_pointer and old_pointer.get("snapshot") != name:
            stale = os.path.join(self.directory, old_pointer["snapshot"])
            try:
                os.remove(stale)
            except OSError:
                pass

        self.snapshot_count += 1
        self.snapshot_bytes += len(blob)
        return path

    def load_latest(self) -> Optional[dict]:
        if not os.path.exists(self.pointer_path):
            return None
        with open(self.pointer_path, "r", encoding="utf-8") as fh:
            pointer = json.load(fh)
        path = os.path.join(self.directory, pointer["snapshot"])
        if not os.path.exists(path):
            raise CheckpointError("pointer references missing snapshot")
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def stats(self) -> dict:
        return {
            "journal_seq": self.seq,
            "journal_bytes": self.journal_bytes,
            "snapshot_count": self.snapshot_count,
            "snapshot_bytes": self.snapshot_bytes,
            "total_bytes_written": self.journal_bytes + self.snapshot_bytes,
        }
