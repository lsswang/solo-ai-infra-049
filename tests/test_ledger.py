"""Accounting guarantees: consumption preservation, refunds, rejection,
unilateral-change re-checks and the unified history query port.
"""

from __future__ import annotations

import pytest

from lightbench import events as ev
from lightbench.engine import DENSE, SPARSE, Engine, run_stream
from lightbench.ledger import Ledger


def _tool(account, call, rev, reserve, consume=0, tool="reserve_mount"):
    return {"type": ev.TOOL, "account": account, "call": call, "rev": rev,
            "tool": tool, "reserve": reserve, "consume": consume}


def _confirm(account, call, rev):
    return {"type": ev.CONFIRM, "account": account, "call": call, "rev": rev}


def _revoke(account, call, release=None):
    event = {"type": ev.REVOKE, "account": account, "call": call}
    if release is not None:
        event["release"] = release
    return event


def _global_quota(cap):
    return {"type": ev.QUOTA, "pool": "global", "capacity": cap}


def _acct_quota(account, cap):
    return {"type": ev.QUOTA, "account": account, "capacity": cap}


class RecordingLedger:
    def __init__(self, global_cap=100, acct_caps=None):
        self.ledger = Ledger()
        self.ledger.set_quota(_global_quota(global_cap))
        for account, cap in (acct_caps or {}).items():
            self.ledger.set_quota(_acct_quota(account, cap))

    def send(self, event):
        if event["type"] == ev.TOOL:
            return self.ledger.ingest_revision(event)
        if event["type"] == ev.CONFIRM:
            return self.ledger.confirm(event)
        if event["type"] == ev.REVOKE:
            return self.ledger.revoke(event)
        return self.ledger.set_quota(event)


# --------------------------------------------------------------------------- #
# Isolation
# --------------------------------------------------------------------------- #
def test_account_and_call_strict_isolation():
    bench = RecordingLedger(acct_caps={"a": 50, "b": 50})
    # Same call number on different accounts must never share a line.
    bench.send(_tool("a", 1, 1, reserve=3, consume=1))
    bench.send(_tool("b", 1, 1, reserve=5, consume=2))
    bench.send(_confirm("a", 1, 1))
    bench.send(_confirm("b", 1, 1))
    a = bench.ledger.entries[("a", 1)]
    b = bench.ledger.entries[("b", 1)]
    assert (a.reserve, a.consume) == (3, 1)
    assert (b.reserve, b.consume) == (5, 2)
    # Distinct calls on one account are also separate ledger lines.
    bench.send(_tool("a", 2, 1, reserve=1, consume=1))
    bench.send(_confirm("a", 2, 1))
    assert bench.ledger.entries[("a", 1)].consume == 1


# --------------------------------------------------------------------------- #
# Preview never books; only confirm books
# --------------------------------------------------------------------------- #
def test_preview_and_unconfirmed_revision_never_consume():
    bench = RecordingLedger(global_cap=10, acct_caps={"a": 10})
    r1 = bench.send(_tool("a", 1, 1, reserve=9, consume=9))
    r2 = bench.send(_tool("a", 1, 2, reserve=8, consume=8))
    assert r1["status"] == "preview"
    assert r2["status"] == "preview" and r2["superseded"] == 1
    totals = bench.ledger.totals()
    assert totals["global_net_used"] == 0
    assert totals["gross_consumed"] == 0
    # The incomplete queue shows only the latest revision.
    incomplete = bench.ledger.query(ev.ST_INCOMPLETE)
    assert incomplete == [{
        "account": "a", "call": 1, "rev": 2, "tool": "reserve_mount",
        "reserve": 8, "consume": 8, "revoked": False}]


def test_only_confirm_books_actual_consumption():
    bench = RecordingLedger(global_cap=10, acct_caps={"a": 10})
    bench.send(_tool("a", 1, 1, reserve=4, consume=2))
    assert bench.ledger.totals()["gross_consumed"] == 0
    result = bench.send(_confirm("a", 1, 1))
    assert result["status"] == ev.ST_CONFIRMED
    totals = bench.ledger.totals()
    assert totals["gross_consumed"] == 2
    assert totals["global_net_used"] == 4


# --------------------------------------------------------------------------- #
# Consumption preservation + bounded refund
# --------------------------------------------------------------------------- #
def test_revoke_returns_only_unused_share_and_keeps_consumption():
    bench = RecordingLedger(global_cap=10, acct_caps={"a": 10})
    bench.send(_tool("a", 1, 1, reserve=5, consume=2))
    bench.send(_confirm("a", 1, 1))
    result = bench.send(_revoke("a", 1))
    # reserve 5, consumed 2 -> at most 3 can come back.
    assert result["released"] == 3
    assert result["consumed_kept"] == 2
    entry = bench.ledger.entries[("a", 1)]
    assert entry.state == ev.ST_REVOKED
    assert entry.consume == 2           # gross consumption never erased
    assert entry.released == 3
    assert entry.outstanding == 0
    totals = bench.ledger.totals()
    assert totals["gross_consumed"] == 2
    assert totals["global_net_used"] == 2  # only the consumed mounts remain


def test_partial_revoke_cannot_touch_consumed_mounts():
    bench = RecordingLedger(global_cap=10, acct_caps={"a": 10})
    bench.send(_tool("a", 1, 1, reserve=5, consume=4))
    bench.send(_confirm("a", 1, 1))
    # Asking for the whole reserve back still caps at the unused part.
    result = bench.send(_revoke("a", 1, release=5))
    assert result["released"] == 1
    assert bench.ledger.entries[("a", 1)].consume == 4
    # A second revoke has nothing left to release.
    again = bench.send(_revoke("a", 1))
    assert again["released"] == 0
    assert again["consumed_kept"] == 4


def test_pre_confirm_revoke_discards_without_pool_movement():
    bench = RecordingLedger(global_cap=10, acct_caps={"a": 10})
    bench.send(_tool("a", 1, 1, reserve=5, consume=2))
    result = bench.send(_revoke("a", 1))
    assert result["released"] == 0
    assert bench.ledger.totals()["global_net_used"] == 0
    # A late confirm of the revoked revision is rejected.
    late = bench.send(_confirm("a", 1, 1))
    assert late["status"] == ev.ST_REJECTED
    assert late["reason"] == ev.R_REVOKED


def test_repeated_revisions_do_not_erase_earlier_consumption():
    """The 'only the last line survives' bug must be impossible."""
    bench = RecordingLedger(global_cap=50, acct_caps={"a": 50})
    bench.send(_tool("a", 1, 1, reserve=3, consume=3))
    bench.send(_confirm("a", 1, 1))
    bench.send(_tool("a", 2, 1, reserve=2, consume=2))
    bench.send(_confirm("a", 2, 1))
    bench.send(_tool("a", 3, 1, reserve=1, consume=1))
    bench.send(_confirm("a", 3, 1))
    totals = bench.ledger.totals()
    assert totals["gross_consumed"] == 6
    assert len(bench.ledger.query(ev.ST_CONFIRMED)) == 3


# --------------------------------------------------------------------------- #
# Over-limit rejection
# --------------------------------------------------------------------------- #
def test_global_pool_shortage_rejects_with_reason_and_keeps_history():
    bench = RecordingLedger(global_cap=5, acct_caps={"a": 50})
    bench.send(_tool("a", 1, 1, reserve=5, consume=2))
    bench.send(_confirm("a", 1, 1))

    bench.send(_tool("a", 2, 1, reserve=1, consume=1))
    rejected = bench.send(_confirm("a", 2, 1))
    assert rejected["status"] == ev.ST_REJECTED
    assert rejected["reason"] == ev.R_GLOBAL_FULL
    assert "global pool has 0 free" in rejected["detail"]
    # Existing consumption is untouched.
    assert bench.ledger.totals()["gross_consumed"] == 2
    assert bench.ledger.entries[("a", 1)].consume == 2


def test_account_allowance_shortage_rejects_only_that_account():
    bench = RecordingLedger(
        global_cap=100, acct_caps={"a": 3, "b": 100})
    bench.send(_tool("a", 1, 1, reserve=4, consume=1))
    rejected = bench.send(_confirm("a", 1, 1))
    assert rejected["reason"] == ev.R_ACCOUNT_FULL
    # The other account proceeds normally despite the first account's cap.
    bench.send(_tool("b", 1, 1, reserve=10, consume=5))
    ok = bench.send(_confirm("b", 1, 1))
    assert ok["status"] == ev.ST_CONFIRMED
    assert bench.ledger.totals()["gross_consumed"] == 5


def test_quota_shrink_does_not_erase_confirmed_consumption():
    bench = RecordingLedger(global_cap=10, acct_caps={"a": 10})
    bench.send(_tool("a", 1, 1, reserve=6, consume=3))
    bench.send(_confirm("a", 1, 1))
    # Shrink the global pool below even the current net usage.
    bench.send(_global_quota(2))
    assert bench.ledger.entries[("a", 1)].consume == 3
    # A new reservation is now refused with a clear reason.
    bench.send(_tool("a", 2, 1, reserve=1, consume=1))
    rejected = bench.send(_confirm("a", 2, 1))
    assert rejected["reason"] == ev.R_GLOBAL_FULL
    assert bench.ledger.totals()["gross_consumed"] == 3


# --------------------------------------------------------------------------- #
# Unilateral change re-checks
# --------------------------------------------------------------------------- #
def test_fixing_entry_while_changing_upstream_revision_moves_ledger():
    bench = RecordingLedger(global_cap=20, acct_caps={"a": 20})
    bench.send(_tool("a", 1, 1, reserve=4, consume=1))
    bench.send(_confirm("a", 1, 1))
    first = bench.ledger.entries[("a", 1)]
    assert (first.reserve, first.consume, first.rev) == (4, 1, 1)

    # A later revision of the same upstream call, separately confirmed.
    result = bench.send(_tool("a", 1, 2, reserve=6, consume=5))
    assert result["status"] == "preview"
    booked = bench.send(_confirm("a", 1, 2))
    assert booked["status"] == ev.ST_CONFIRMED
    assert booked["superseded_rev"] == 1

    # The old immutable entry is preserved in history (its consumed mount is
    # never erased) while the latest index points at the new revision.
    history = bench.ledger.query(ev.ST_SUPERSEDED)
    assert any(e["rev"] == 1 and e["consume"] == 1 for e in history)
    latest = bench.ledger.entries[("a", 1)]
    assert (latest.rev, latest.reserve, latest.consume) == (2, 6, 5)
    # Gross consumption history keeps both recorded consumptions.
    assert bench.ledger.totals()["gross_consumed"] == 1 + 5
    # The live pool carries the new reservation plus the prior entry's
    # permanently consumed share (the superseded entry keeps its 1 consumed).
    assert bench.ledger.totals()["global_net_used"] == 1 + 6


def test_locked_commitment_with_shrunk_pool_only_blocks_new_reservation():
    bench = RecordingLedger(
        global_cap=10, acct_caps={"a": 10, "b": 10})
    # Lock in one confirmed commitment.
    bench.send(_tool("a", 1, 1, reserve=4, consume=2))
    bench.send(_confirm("a", 1, 1))
    # Shrink the pool below the next reservation but leave one mount for the
    # other account, isolating the block to this single new reservation.
    bench.send(_global_quota(5))
    bench.send(_tool("a", 2, 1, reserve=3, consume=1))
    blocked = bench.send(_confirm("a", 2, 1))
    assert blocked["status"] == ev.ST_REJECTED
    assert blocked["reason"] == ev.R_GLOBAL_FULL
    # The locked consumption survives; the non-limited account still works.
    assert bench.ledger.entries[("a", 1)].consume == 2
    bench.send(_tool("b", 1, 1, reserve=1, consume=1))
    other = bench.send(_confirm("b", 1, 1))
    assert other["status"] == ev.ST_CONFIRMED


# --------------------------------------------------------------------------- #
# Idempotency and stale/unknown revisions
# --------------------------------------------------------------------------- #
def test_duplicate_confirm_is_idempotent():
    bench = RecordingLedger(global_cap=10, acct_caps={"a": 10})
    bench.send(_tool("a", 1, 1, reserve=3, consume=2))
    first = bench.send(_confirm("a", 1, 1))
    second = bench.send(_confirm("a", 1, 1))
    assert first["status"] == ev.ST_CONFIRMED
    assert second["status"] == "duplicate"
    assert bench.ledger.totals()["gross_consumed"] == 2
    assert bench.ledger.totals()["global_net_used"] == 3


def test_stale_and_unknown_revision_confirms_are_rejected():
    bench = RecordingLedger(global_cap=10, acct_caps={"a": 10})
    bench.send(_tool("a", 1, 1, reserve=2, consume=1))
    bench.send(_tool("a", 1, 2, reserve=2, consume=1))
    stale = bench.send(_confirm("a", 1, 1))
    assert stale["reason"] == ev.R_STALE_REV
    unknown = bench.ledger.confirm(_confirm("a", 99, 1))
    assert unknown["reason"] == ev.R_UNKNOWN_REV


# --------------------------------------------------------------------------- #
# Unified query port
# --------------------------------------------------------------------------- #
def test_unified_query_port_covers_all_four_states():
    bench = RecordingLedger(global_cap=10, acct_caps={"a": 10, "b": 10})
    bench.send(_tool("a", 1, 1, reserve=2, consume=1))
    bench.send(_confirm("a", 1, 1))            # confirmed
    bench.send(_tool("a", 2, 1, reserve=2, consume=1))
    bench.send(_revoke("a", 2))                # revoked pre-confirm
    bench.send(_tool("a", 3, 1, reserve=99, consume=1))
    bench.send(_confirm("a", 3, 1))            # rejected
    bench.send(_tool("b", 1, 1, reserve=1))    # incomplete
    by_state = {
        state: bench.ledger.query(state)
        for state in (ev.ST_CONFIRMED, ev.ST_REVOKED,
                      ev.ST_REJECTED, ev.ST_INCOMPLETE)
    }
    assert {(e["account"], e["call"]) for e in by_state[ev.ST_CONFIRMED]} \
        == {("a", 1)}
    assert {(e["account"], e["call"]) for e in by_state[ev.ST_REVOKED]} \
        == {("a", 2)}
    assert {(e["account"], e["call"]) for e in by_state[ev.ST_REJECTED]} \
        == {("a", 3)}
    assert {(e["account"], e["call"]) for e in by_state[ev.ST_INCOMPLETE]} \
        == {("b", 1)}
    # Account-scoped queries.
    assert bench.ledger.query(ev.ST_CONFIRMED, account="b") == []
    assert bench.ledger.query(ev.ST_INCOMPLETE, account="b")[0]["call"] == 1


# --------------------------------------------------------------------------- #
# Engine-level streaming behavior and preview timing
# --------------------------------------------------------------------------- #
def _encode(events):
    import json
    return " ".join(json.dumps(e, separators=(",", ":")) for e in events).encode()


def test_engine_preview_fires_before_stream_end_and_never_books():
    ledger = Ledger()
    ledger.set_quota(_global_quota(10))
    ledger.set_quota(_acct_quota("a", 10))
    previews = []
    engine = Engine(ledger, on_preview=lambda p: previews.append(p))
    stream = _encode([
        _tool("a", 1, 1, reserve=3, consume=2),
        _tool("a", 2, 1, reserve=1, consume=1),
        _confirm("a", 1, 1),
    ])
    # Feed only the first frame; preview must already be visible.
    first = stream.index(b"}") + 1
    engine.feed(stream[:first])
    assert len(previews) == 1
    assert previews[0]["reserve"] == 3
    # The preview is available as soon as the frame closes, before the rest
    # of the stream is consumed (its offset lies inside the fed prefix).
    assert engine.stats.first_preview_offset is not None
    assert engine.stats.first_preview_offset <= len(stream[:first])
    assert engine.stats.first_preview_offset < len(stream)
    assert ledger.totals()["global_net_used"] == 0
    engine.feed(stream[first:])
    engine.finish()
    assert ledger.totals()["gross_consumed"] == 2
    # The second call is still only a preview.
    assert len(ledger.query(ev.ST_INCOMPLETE)) == 1


def test_engine_invalid_frame_is_counted_not_booked():
    ledger = Ledger()
    ledger.set_quota(_global_quota(10))
    engine = Engine(ledger)
    stream = b'{"type":"tool"} ' + _encode([_tool("a", 1, 1, 1, 1)])
    engine.feed(stream)
    engine.finish()
    assert engine.stats.invalid_frames == 1
    assert engine.stats.events_ok == 1
    assert ledger.totals()["global_net_used"] == 0


def test_engine_dense_and_sparse_policies_run_identical_ledgers(tmp_path):
    import json
    events = [_global_quota(20), _acct_quota("a", 20)]
    for call in range(1, 9):
        events += [_tool("a", call, 1, reserve=2, consume=1),
                   _confirm("a", call, 1)]
    stream = _encode(events)

    dense_dir = tmp_path / "dense"
    sparse_dir = tmp_path / "sparse"
    dense = run_stream(
        stream, store=__import__("lightbench.checkpoint", fromlist=["x"])
        .CheckpointStore(str(dense_dir)), policy=DENSE)
    sparse = run_stream(
        stream, store=__import__("lightbench.checkpoint", fromlist=["x"])
        .CheckpointStore(str(sparse_dir)), policy=SPARSE, snapshot_every=3)
    assert dense.totals() == sparse.totals()
    # Dense writes strictly more snapshots than sparse for this stream.
    assert dense.store.snapshot_count > sparse.store.snapshot_count
