"""Streaming engine: parse -> validate -> preview -> book, with checkpoints.

The engine wires the byte-level :class:`JsonStreamParser` to the
:class:`Ledger`.  Layout guarantees:

* a complete, legal ``tool`` frame becomes an editable preview immediately,
  while the stream is still flowing — previews never move the pools;
* only a ``confirm`` books actual consumption;
* checkpoints are written exclusively at event boundaries, either after every
  event (dense) or every ``snapshot_every`` events (sparse);
* :meth:`resume` re-reads only the bytes after the latest boundary checkpoint
  and converges to the same ledger as an uninterrupted run — no double charge,
  no lost confirmation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, List, Optional

from . import events as ev
from .checkpoint import CheckpointStore
from .exceptions import CheckpointError, EventError
from .ledger import Ledger
from .stream import JsonStreamParser

PreviewCallback = Callable[[dict], None]

DENSE = "dense"
SPARSE = "sparse"


@dataclass(slots=True)
class StreamStats:
    bytes_fed: int = 0
    frames_seen: int = 0
    events_ok: int = 0
    invalid_frames: int = 0
    previews: int = 0
    confirmed: int = 0
    rejected: int = 0
    revoked: int = 0
    checkpoints: int = 0
    # Absolute stream offset at which the first preview became available.
    first_preview_offset: Optional[int] = None
    bytes_reread_on_resume: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class Engine:
    """One streaming consumption session over a :class:`Ledger`."""

    def __init__(self, ledger: Optional[Ledger] = None, *,
                 store: Optional[CheckpointStore] = None,
                 policy: str = SPARSE,
                 snapshot_every: int = 64,
                 on_preview: Optional[PreviewCallback] = None,
                 max_inflight: int = 4096) -> None:
        if policy not in (DENSE, SPARSE):
            raise ValueError("policy must be 'dense' or 'sparse'")
        self.ledger = ledger or Ledger()
        if store is not None and self.ledger._sink is None:
            self.ledger._sink = store.append_journal
        self.store = store
        self.policy = policy
        self.snapshot_every = max(1, snapshot_every)
        self.on_preview = on_preview
        self.max_inflight = max_inflight
        self.parser = JsonStreamParser()
        self.stats = StreamStats()
        # Populated by resume(): the boundary offset consumption restarted at.
        self.resume_from_offset = 0
        self._events_since_snapshot = 0
        self._snapshot_seq = store.seq if store else 0

    # ------------------------------------------------------------------ #
    # Streaming intake
    # ------------------------------------------------------------------ #
    def feed(self, chunk: bytes) -> List[dict]:
        """Feed one arbitrary chunk (may be empty or a single byte)."""
        self.stats.bytes_fed += len(chunk)
        results: List[dict] = []
        self.parser.feed(chunk, keep=True)
        for frame, offset in self.parser.drain_events():
            self.stats.frames_seen += 1
            results.append(self._handle(frame, offset))
        return results

    def finish(self) -> List[dict]:
        """Close the stream; propagate a half-frame error if present."""
        # Validate termination first, then drain any buffered frames with
        # their exact completion offsets (end() itself drains without them).
        self.parser.validate_end()
        results = [self._handle(frame, offset)
                   for frame, offset in self.parser.drain_events()]
        self.stats.frames_seen += len(results)
        return results
    def _handle(self, frame: dict, offset: int) -> dict:
        try:
            event = ev.validate(frame)
        except EventError as exc:
            self.stats.invalid_frames += 1
            outcome = {"status": "invalid", "offset": offset,
                       "reason": ev.R_BAD_EVENT, "detail": str(exc),
                       "frame": frame}
            self._maybe_checkpoint(offset)
            return outcome

        self.stats.events_ok += 1
        etype = event["type"]
        if etype == ev.TOOL:
            result = self.ledger.ingest_revision(event)
            if result["status"] == "preview":
                self.stats.previews += 1
                if self.stats.first_preview_offset is None:
                    self.stats.first_preview_offset = offset
                if self.on_preview is not None:
                    self.on_preview(result["preview"])
            outcome = result
        elif etype == ev.CONFIRM:
            outcome = self.ledger.confirm(event)
            if outcome["status"] == ev.ST_CONFIRMED:
                self.stats.confirmed += 1
            elif outcome["status"] == ev.ST_REJECTED:
                self.stats.rejected += 1
        elif etype == ev.REVOKE:
            outcome = self.ledger.revoke(event)
            if outcome["status"] == ev.ST_REVOKED:
                self.stats.revoked += 1
        else:
            outcome = self.ledger.set_quota(event)

        outcome["offset"] = offset
        self._maybe_checkpoint(offset)
        return outcome

    # ------------------------------------------------------------------ #
    # Checkpoint placement
    # ------------------------------------------------------------------ #
    def _maybe_checkpoint(self, offset: int) -> None:
        if self.store is None:
            return
        if self.policy == DENSE:
            self._take_snapshot(offset)
            return
        self._events_since_snapshot += 1
        if self._events_since_snapshot >= self.snapshot_every:
            self._take_snapshot(offset)
            self._events_since_snapshot = 0

    def _take_snapshot(self, offset: int) -> None:
        payload = {
            "offset": offset,
            "seq": self.store.seq,
            "stats": self.stats.to_dict(),
            "ledger": self.ledger.snapshot_state(),
        }
        self.store.save_snapshot(payload)
        self._snapshot_seq = self.store.seq
        self.stats.checkpoints += 1

    # ------------------------------------------------------------------ #
    # Resume after a dropped connection
    # ------------------------------------------------------------------ #
    @classmethod
    def resume(cls, data: bytes, store: CheckpointStore, *,
               cut_offset: Optional[int] = None,
               policy: str = SPARSE,
               snapshot_every: int = 64,
               on_preview: Optional[PreviewCallback] = None,
               max_inflight: int = 4096) -> "Engine":
        """Reconstruct an engine at a checkpoint and consume the tail.

        ``data`` is the full original stream.  The engine starts at the byte
        following the latest boundary snapshot; only those bytes are
        re-scanned.  Confirmed decisions already in the journal are rebuilt
        first, so replayed confirms collapse to idempotent duplicates instead
        of being charged twice.
        """
        snapshot = store.load_latest()
        ledger = Ledger(sink=store.append_journal)
        if snapshot is not None:
            # The snapshot is a complete, self-contained ledger image at an
            # event boundary.  Treat it as authoritative: do NOT also replay
            # journal decisions it already contains (that would double-book).
            # The journal is only the recovery source when no snapshot exists.
            ledger.restore_state(snapshot["ledger"])
            start = snapshot["offset"]
            prior_stats = dict(snapshot["stats"])
            journal_cursor = store.seq
        else:
            start = 0
            prior_stats = {}
            ledger.replay(store.journal_records(0))
            journal_cursor = store.seq

        if cut_offset is not None and cut_offset < start:
            raise CheckpointError(
                f"cut offset {cut_offset} precedes checkpoint {start}")
        end = len(data) if cut_offset is None else cut_offset
        if start > end:
            raise CheckpointError(
                f"checkpoint offset {start} beyond cut {end}")

        engine = cls(ledger, store=store, policy=policy,
                     snapshot_every=snapshot_every, on_preview=on_preview,
                     max_inflight=max_inflight)
        engine.resume_from_offset = start
        for key, value in prior_stats.items():
            setattr(engine.stats, key, value)
        engine.stats.bytes_reread_on_resume = max(0, end - start)
        engine.stats.bytes_fed = end

        if end > start:
            tail = data[start:end]
            engine.feed(tail)
        return engine

    # ------------------------------------------------------------------ #
    # Convenience
    # ------------------------------------------------------------------ #
    def query(self, state: str, *, account: Optional[str] = None):
        return self.ledger.query(state, account=account)

    def totals(self) -> dict:
        return self.ledger.totals()


def run_stream(data: bytes, *, store: Optional[CheckpointStore] = None,
               policy: str = SPARSE, snapshot_every: int = 64,
               on_preview: Optional[PreviewCallback] = None
               ) -> Engine:
    """Consume a complete byte string through a fresh engine."""
    engine = Engine(store=store, policy=policy,
                    snapshot_every=snapshot_every, on_preview=on_preview)
    engine.feed(data)
    engine.finish()
    return engine
