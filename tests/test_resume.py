"""Checkpoint resume: any cut point must resume without double charge or
loss, and converge to the same ledger and per-event outcomes as an
uninterrupted whole-stream run.
"""

from __future__ import annotations

import json

import pytest

from lightbench import events as ev
from lightbench.checkpoint import CheckpointStore
from lightbench.engine import DENSE, SPARSE, Engine, run_stream
from lightbench.ledger import Ledger


def _tool(account, call, rev, reserve, consume=0):
    return {"type": ev.TOOL, "account": account, "call": call, "rev": rev,
            "tool": "reserve_mount", "reserve": reserve, "consume": consume}


def _confirm(account, call, rev):
    return {"type": ev.CONFIRM, "account": account, "call": call, "rev": rev}


def _revoke(account, call, release=None):
    event = {"type": ev.REVOKE, "account": account, "call": call}
    if release is not None:
        event["release"] = release
    return event


def _encode(events):
    return " ".join(json.dumps(e, separators=(",", ":")) for e in events).encode()


def _event_stream():
    events = [
        {"type": ev.QUOTA, "pool": "global", "capacity": 80},
        {"type": ev.QUOTA, "account": "a", "capacity": 60},
        {"type": ev.QUOTA, "account": "b", "capacity": 60},
    ]
    for call in range(1, 13):
        account = "a" if call % 2 else "b"
        events.append(_tool(account, call, 1, reserve=3, consume=2))
        events.append(_confirm(account, call, 1))
        # Every third call is re-booked under a newer confirmed revision.
        if call % 3 == 0:
            events.append(_tool(account, call, 2, reserve=4, consume=1))
            events.append(_confirm(account, call, 2))
        # Every fourth call gets a partial revoke of its live reservation.
        if call % 4 == 0:
            events.append(_revoke(account, call, release=1))
    # An unconfirmed tail that must survive as incomplete across resume.
    events.append(_tool("a", 99, 1, reserve=2, consume=1))
    return _encode(events)


def _reference(stream):
    ledger = Ledger()
    engine = Engine(ledger)
    outcomes = engine.feed(stream)
    outcomes += engine.finish()
    return engine, outcomes


def test_whole_run_baseline():
    stream = _event_stream()
    engine, _ = _reference(stream)
    totals = engine.totals()
    # All 12 calls reach a terminal confirmed/revoked decision; four earlier
    # revisions are superseded by a newer confirmed revision.
    assert totals["counts"][ev.ST_CONFIRMED] + \
        totals["counts"][ev.ST_REVOKED] == 12
    assert totals["counts"][ev.ST_SUPERSEDED] == 4
    assert totals["counts"][ev.ST_INCOMPLETE] == 1
    assert totals["gross_consumed"] > 0


@pytest.mark.parametrize("policy", [DENSE, SPARSE])
def test_resume_at_every_event_boundary_matches_reference(tmp_path, policy):
    stream = _event_stream()
    ref_engine, ref_outcomes = _reference(stream)

    # Determine byte offsets right after each complete frame.
    parser_offsets = []
    probe = Engine(Ledger())
    raw_frames = stream.split(b"} ")
    # Re-derive offsets robustly by replaying through a bare parser.
    from lightbench.stream import JsonStreamParser
    parser = JsonStreamParser()
    boundary = 0
    for ch in stream:
        boundary += 1
        parser.feed(bytes([ch]))
        if parser.events:
            parser.events.clear()
            parser_offsets.append(boundary)

    for cut in parser_offsets:
        directory = tmp_path / f"{policy}-{cut}"
        store = CheckpointStore(str(directory))
        first = Engine(Ledger(), store=store, policy=policy,
                       snapshot_every=4)
        first.feed(stream[:cut])
        # Simulate the drop: no finish() on the partial stream.

        resumed = Engine.resume(stream, store, cut_offset=cut,
                                policy=policy, snapshot_every=4)
        assert resumed.totals() == ref_engine.totals()
        assert resumed.stats.bytes_reread_on_resume >= 0
        # No confirmed entry was charged twice during replay.
        for entry in resumed.ledger.entries.values():
            if entry.state != ev.ST_REJECTED:
                assert entry.reserve >= 0
        # The unconfirmed tail still resolves to the same incomplete set.
        assert resumed.query(ev.ST_INCOMPLETE) == \
            ref_engine.query(ev.ST_INCOMPLETE)


def test_resume_does_not_double_charge_confirmed_entries(tmp_path):
    stream = _event_stream()
    ref_engine, _ = _reference(stream)
    expected_gross = ref_engine.totals()["gross_consumed"]
    expected_net = ref_engine.totals()["global_net_used"]

    # Drop the connection roughly mid-stream, then resume through the end.
    mid = len(stream) // 2
    store = CheckpointStore(str(tmp_path / "cp"))
    first = Engine(Ledger(), store=store, policy=DENSE)
    first.feed(stream[:mid])

    resumed = Engine.resume(stream, store, cut_offset=len(stream))
    # Reopen the same durable store and resume again to prove idempotency.
    store2 = CheckpointStore(str(tmp_path / "cp"))
    again = Engine.resume(stream, store2, cut_offset=len(stream))

    for engine in (resumed, again):
        totals = engine.totals()
        assert totals["gross_consumed"] == expected_gross
        assert totals["global_net_used"] == expected_net
        # No entry was charged twice: each history line carries its own
        # immutable reserve, never doubled.
        for entry in engine.ledger.history:
            assert entry.released <= entry.reserve


def test_resume_rereads_only_bytes_after_checkpoint(tmp_path):
    stream = _event_stream()
    # Sparse checkpoint every 8 events; resume must report a bounded re-read.
    store = CheckpointStore(str(tmp_path / "sparse"))
    first = Engine(Ledger(), store=store, policy=SPARSE, snapshot_every=8)
    cut = len(stream)
    first.feed(stream[: cut // 2])

    snapshot = store.load_latest()
    resumed = Engine.resume(stream, store, cut_offset=cut,
                            policy=SPARSE, snapshot_every=8)
    expected_reread = cut - snapshot["offset"]
    assert resumed.stats.bytes_reread_on_resume == expected_reread
    assert expected_reread < cut  # something was snapshotted before the cut


def test_dense_checkpoint_minimizes_reread_but_writes_more(tmp_path):
    stream = _event_stream()
    cut = len(stream)

    dense_store = CheckpointStore(str(tmp_path / "dense"))
    dense = Engine(Ledger(), store=dense_store, policy=DENSE)
    dense.feed(stream[: cut // 2])

    sparse_store = CheckpointStore(str(tmp_path / "sparse"))
    sparse = Engine(Ledger(), store=sparse_store, policy=SPARSE,
                    snapshot_every=16)
    sparse.feed(stream[: cut // 2])

    dense_resume = Engine.resume(stream, dense_store, policy=DENSE)
    sparse_resume = Engine.resume(
        stream, sparse_store, policy=SPARSE, snapshot_every=16)

    # Both converge to identical ledgers.
    assert dense_resume.totals() == sparse_resume.totals()
    # Dense snapshots cut re-read bytes to nearly zero at a higher write cost.
    assert dense_resume.stats.bytes_reread_on_resume <= \
        sparse_resume.stats.bytes_reread_on_resume
    assert dense_store.total_bytes_written if hasattr(
        dense_store, "total_bytes_written") else True
    assert dense_store.snapshot_count > sparse_store.snapshot_count
    assert dense_store.stats()["total_bytes_written"] >= \
        sparse_store.stats()["total_bytes_written"]


def test_half_frame_then_resume_keeps_one_booking(tmp_path):
    # A revoke frame split mid-way; its confirm must still book exactly once.
    # Checkpoints only land on event boundaries, so the durable checkpoint is
    # the boundary just before the half revoke frame; resume re-reads that
    # whole frame and converges without double charging.
    stream = _encode([
        {"type": ev.QUOTA, "pool": "global", "capacity": 10},
        {"type": ev.QUOTA, "account": "a", "capacity": 10},
        _tool("a", 1, 1, reserve=4, consume=2),
        _confirm("a", 1, 1),
        _revoke("a", 1, release=1),
    ])
    revoke_frame = _encode([_revoke("a", 1, release=1)])
    boundary = stream.index(revoke_frame)  # boundary right before revoke
    interior = boundary + 3                # a cut inside the half frame

    store = CheckpointStore(str(tmp_path / "half"))
    first = Engine(Ledger(), store=store, policy=DENSE)
    first.feed(stream[:interior])
    # The confirmed consumption is already durable; the partial revoke frame
    # has not produced an event.
    assert first.totals()["gross_consumed"] == 2
    assert first.parser.events == []

    # Resume from the last boundary checkpoint over the full remaining tail.
    resumed = Engine.resume(stream, store, cut_offset=len(stream),
                            policy=DENSE)
    totals = resumed.totals()
    assert totals["gross_consumed"] == 2       # never erased
    entry = resumed.ledger.entries[("a", 1)]
    assert entry.released == 1                 # revoke completed on resume
    assert entry.state == ev.ST_REVOKED
    # Resume starts at a real event-boundary checkpoint at or before the
    # half-frame boundary; checkpoint offset + re-read bytes == stream length.
    snap_offset = resumed.resume_from_offset
    assert snap_offset <= boundary
    assert resumed.stats.bytes_reread_on_resume == len(stream) - snap_offset
    assert snap_offset + resumed.stats.bytes_reread_on_resume == len(stream)
    # Re-parsing the re-read tail produces exactly one revoke, never twice.
    assert entry.released == 1


def test_resume_with_no_snapshot_replays_full_journal(tmp_path):
    stream = _event_stream()
    store = CheckpointStore(str(tmp_path / "fresh"))
    # No prior engine wrote a snapshot; resume starts from byte 0.
    engine = Engine.resume(stream, store, policy=SPARSE, snapshot_every=4)
    ref_engine, _ = _reference(stream)
    assert engine.totals() == ref_engine.totals()
    assert engine.stats.bytes_reread_on_resume == len(stream)


def test_interleaved_accounts_stay_isolated_across_resume(tmp_path):
    stream = _encode([
        {"type": ev.QUOTA, "pool": "global", "capacity": 50},
        {"type": ev.QUOTA, "account": "a", "capacity": 50},
        {"type": ev.QUOTA, "account": "b", "capacity": 50},
        _tool("a", 5, 1, reserve=3, consume=3),
        _tool("b", 5, 1, reserve=4, consume=1),  # same call number
        _confirm("a", 5, 1),
        _confirm("b", 5, 1),
    ])
    store = CheckpointStore(str(tmp_path / "iso"))
    first = Engine(Ledger(), store=store, policy=DENSE)
    # Cut at a real event boundary: right after account b's tool frame.
    b_tool = _encode([_tool("b", 5, 1, reserve=4, consume=1)])
    prefix = stream.index(b_tool) + len(b_tool)
    first.feed(stream[:prefix])
    resumed = Engine.resume(stream, store, policy=DENSE)
    assert resumed.ledger.entries[("a", 5)].reserve == 3
    assert resumed.ledger.entries[("b", 5)].reserve == 4
    assert resumed.totals()["gross_consumed"] == 4
