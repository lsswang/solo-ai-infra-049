"""Test-mount ledger: global pool, per-account allowances and consumption.

Hard rules enforced here:

* A confirmed revision records **gross actual consumption** as an immutable
  ledger entry. No later revision or revoke may erase a recorded entry.
* A revoke after confirmation can only put back the still-unused part of that
  entry (what was reserved but not actually consumed and not yet released),
  and only up to what the global pool can absorb — consumed mounts stay booked.
* If the global pool or the account allowance cannot cover a new reservation,
  the reservation is rejected with an explicit reason; existing entries and
  every other account are untouched.
* Every decision is journaled so a restart rebuilds identical state and
  replays never double-charge.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional

from . import events as ev

JournalSink = Callable[[dict], None]


@dataclass(slots=True)
class Entry:
    """One immutable accounting line for one confirmed ``(account, call)``."""

    account: str
    call: int
    rev: int
    tool: str
    reserve: int          # mounts held by this entry
    consume: int          # mounts actually consumed (never erased)
    state: str            # confirmed | revoked | rejected
    released: int = 0     # mounts returned to the global pool
    reason: Optional[str] = None
    detail: str = ""

    @property
    def outstanding(self) -> int:
        """Mounts still eligible for release: never exceeds the unused part.

        The consumed share (``consume``) is permanently booked, so the
        releasable ceiling is ``reserve - consume - released``.
        """
        return max(0, self.reserve - self.consume - self.released)

    def to_dict(self) -> dict:
        return {
            "account": self.account, "call": self.call, "rev": self.rev,
            "tool": self.tool, "reserve": self.reserve,
            "consume": self.consume, "state": self.state,
            "released": self.released, "reason": self.reason,
            "detail": self.detail,
        }


@dataclass(slots=True)
class _Pending:
    """A received but not yet confirmed revision (preview only, no booking)."""

    account: str
    call: int
    rev: int
    tool: str
    reserve: int
    consume: int
    revoked: bool = False


class Ledger:
    """Global pool + per-account allowances + the immutable journal."""

    def __init__(self, global_capacity: int = 0,
                 sink: Optional[JournalSink] = None) -> None:
        self.global_capacity = global_capacity
        self.account_capacity: dict[str, int] = {}
        # (account, call) -> latest unconfirmed revision
        self.pending: dict[tuple[str, int], _Pending] = {}
        # (account, call) -> latest booking decision (confirmed/rejected)
        self.entries: dict[tuple[str, int], Entry] = {}
        # Append-only immutable history: every confirmed/rejected decision,
        # including superseded revisions, so recorded consumption can never
        # be erased by a later revision overwriting the same key.
        self.history: List[Entry] = []
        self._net_global = 0          # sum(reserve - released) over booked
        self._net_account: dict[str, int] = {}
        self.rejected_log: List[Entry] = []
        self._sink = sink

    # ------------------------------------------------------------------ #
    # Journaling
    # ------------------------------------------------------------------ #
    def _emit(self, record: dict) -> None:
        if self._sink is not None:
            self._sink(record)

    def replay(self, records: Iterable[dict]) -> None:
        """Rebuild ledger state from durable journal records."""
        for rec in records:
            kind = rec["kind"]
            if kind == "quota":
                if "pool" in rec:
                    self.global_capacity = rec["capacity"]
                else:
                    self.account_capacity[rec["account"]] = rec["capacity"]
            elif kind == "decision":
                entry = Entry(**rec["entry"])
                key = (entry.account, entry.call)
                self.entries[key] = entry
                self.history.append(entry)
                if entry.state == ev.ST_REJECTED:
                    self.rejected_log.append(entry)
                elif entry.state == ev.ST_SUPERSEDED:
                    held = entry.reserve - entry.released
                    self._net_global += held
                    self._net_account[entry.account] = \
                        self._net_account.get(entry.account, 0) + held
                else:
                    self._net_global += entry.reserve - entry.released
                    self._net_account[entry.account] = (
                        self._net_account.get(entry.account, 0)
                        + entry.reserve - entry.released)
            elif kind == "release":
                entry = self.entries[(rec["account"], rec["call"])]
                delta = rec["delta"]
                # entry is the shared history object, so this updates both
                # the latest index and the immutable history in one place.
                entry.released += delta
                entry.state = rec.get("new_state", ev.ST_REVOKED)
                self._net_global -= delta
                self._net_account[entry.account] -= delta
            else:
                raise ValueError(f"unknown journal record {kind!r}")

    # ------------------------------------------------------------------ #
    # Revision intake (previews; never touches the pools)
    # ------------------------------------------------------------------ #
    def ingest_revision(self, event: dict) -> dict:
        key = (event["account"], event["call"])
        existing = self.pending.get(key)
        superseded = None
        if existing is not None:
            if event["rev"] < existing.rev:
                return {"status": "ignored_stale", "key": key,
                        "reason": ev.R_STALE_REV, "rev": event["rev"]}
            superseded = existing.rev
        self.pending[key] = _Pending(
            account=event["account"], call=event["call"], rev=event["rev"],
            tool=event["tool"], reserve=event["reserve"],
            consume=event["consume"])
        return {"status": "preview", "key": key, "rev": event["rev"],
                "superseded": superseded,
                "preview": self.snapshot_pending(key)}

    def snapshot_pending(self, key: tuple[str, int]) -> Optional[dict]:
        p = self.pending.get(key)
        if p is None:
            return None
        return {"account": p.account, "call": p.call, "rev": p.rev,
                "tool": p.tool, "reserve": p.reserve, "consume": p.consume,
                "revoked": p.revoked}

    def pending_keys(self) -> list[tuple[str, int]]:
        return list(self.pending)

    # ------------------------------------------------------------------ #
    # Confirmation (the only path that books actual consumption)
    # ------------------------------------------------------------------ #
    def confirm(self, event: dict) -> dict:
        key = (event["account"], event["call"])
        prior = self.entries.get(key)
        pending = self.pending.get(key)

        # A revision that was revoked before it was ever booked can never be
        # confirmed; report the precise reason.
        if prior is not None and prior.state == ev.ST_REVOKED and \
                prior.reason == ev.R_REVOKED and \
                (pending is None or pending.rev <= prior.rev):
            self.pending.pop(key, None)
            return {"status": ev.ST_REJECTED, "key": key, "entry": prior,
                    "reason": ev.R_REVOKED,
                    "detail": "revision was revoked before confirmation"}

        if prior is not None and prior.state == ev.ST_CONFIRMED:
            if pending is None or pending.rev == prior.rev:
                # Idempotent re-confirm of the same revision: never re-charge.
                self.pending.pop(key, None)
                return {"status": "duplicate", "key": key, "entry": prior,
                        "reason": ev.R_DUPLICATE}
            # A strictly newer revision re-books the same commitment.  The
            # old entry stays immutable in history; its still-held mounts are
            # released before the new reservation is charged against pools.
            if pending.rev < prior.rev:
                self.pending.pop(key, None)
                return self._reject(key, event, ev.R_STALE_REV,
                                    f"confirm rev {pending.rev} older than "
                                    f"booked rev {prior.rev}")
        if prior is not None and prior.state == ev.ST_REJECTED:
            # A rejection is terminal for that revision; only a strictly
            # newer revision may open a fresh decision.
            if pending is None or pending.rev <= prior.rev:
                self.pending.pop(key, None)
                return {"status": ev.ST_REJECTED, "key": key, "entry": prior,
                        "reason": ev.R_DUPLICATE,
                        "detail": "call already decided: " + prior.detail}

        if pending is None:
            return self._reject(key, event, ev.R_UNKNOWN_REV,
                                "no unconfirmed revision for this call")
        if pending.revoked:
            return self._reject(key, event, ev.R_REVOKED,
                                "revision was revoked before confirmation")
        if event["rev"] != pending.rev:
            return self._reject(
                key, event, ev.R_STALE_REV,
                f"confirm rev {event['rev']} != current rev {pending.rev}")

        account_cap = self.account_capacity.get(pending.account, 0)
        net_acct = self._net_account.get(pending.account, 0)
        net_global = self._net_global

        # Re-booking first frees the prior entry's outstanding mounts.  The
        # pool currently carries (reserve - already_released); after the
        # release it carries only the permanently consumed share.
        prior_release = 0
        if prior is not None and prior.state == ev.ST_CONFIRMED:
            prior_release = prior.outstanding
            # Net contribution the prior entry still holds right now.
            prior_held = prior.reserve - prior.released
            effective_global = net_global - prior_release
            effective_acct = net_acct - prior_release
        else:
            prior_held = 0
            effective_global = net_global
            effective_acct = net_acct

        if effective_global + pending.reserve > self.global_capacity:
            return self._reject(
                key, event, ev.R_GLOBAL_FULL,
                f"need {pending.reserve} mount(s), global pool has "
                f"{max(0, self.global_capacity - effective_global)} free "
                f"(capacity {self.global_capacity}, in use "
                f"{effective_global})")
        if effective_acct + pending.reserve > account_cap:
            return self._reject(
                key, event, ev.R_ACCOUNT_FULL,
                f"need {pending.reserve} mount(s), account allowance has "
                f"{max(0, account_cap - effective_acct)} free "
                f"(cap {account_cap}, in use {effective_acct})")

        if prior is not None and prior.state == ev.ST_CONFIRMED and \
                prior_release:
            prior.released += prior_release
            # The prior revision leaves the live pool because a strictly
            # newer revision re-books the same commitment; its consumed
            # history is retained under a distinct lifecycle state.
            prior.state = ev.ST_SUPERSEDED
            self._net_global -= prior_release
            self._net_account[prior.account] -= prior_release
            self._emit({"kind": "release", "account": prior.account,
                        "call": prior.call, "delta": prior_release,
                        "new_state": ev.ST_SUPERSEDED})

        entry = Entry(account=pending.account, call=pending.call,
                      rev=pending.rev, tool=pending.tool,
                      reserve=pending.reserve, consume=pending.consume,
                      state=ev.ST_CONFIRMED)
        self.entries[key] = entry
        self.history.append(entry)
        self._net_global += entry.reserve
        self._net_account[entry.account] = \
            self._net_account.get(entry.account, 0) + entry.reserve
        self.pending.pop(key, None)
        self._emit({"kind": "decision", "entry": entry.to_dict()})
        return {"status": ev.ST_CONFIRMED, "key": key, "entry": entry,
                "superseded_rev": prior.rev if prior is not None else None}

    def _reject(self, key: tuple[str, int], event: dict, reason: str,
                detail: str) -> dict:
        pending = self.pending.get(key)
        entry = Entry(
            account=key[0], call=key[1],
            rev=event.get("rev", pending.rev if pending else 0),
            tool=pending.tool if pending else "",
            reserve=pending.reserve if pending else 0,
            consume=pending.consume if pending else 0,
            state=ev.ST_REJECTED, reason=reason, detail=detail)
        self.entries[key] = entry
        self.history.append(entry)
        self.rejected_log.append(entry)
        self.pending.pop(key, None)
        self._emit({"kind": "decision", "entry": entry.to_dict()})
        return {"status": ev.ST_REJECTED, "key": key, "entry": entry,
                "reason": reason, "detail": detail}

    # ------------------------------------------------------------------ #
    # Revocation: pre-confirm discard vs. post-confirm partial release
    # ------------------------------------------------------------------ #
    def revoke(self, event: dict) -> dict:
        key = (event["account"], event["call"])
        pending = self.pending.get(key)
        if pending is not None:
            # Never confirmed: the revision never touched the pools.  Record
            # a zero-consumption revoked entry for the history/query port and
            # drop the pending state.
            entry = Entry(account=pending.account, call=pending.call,
                          rev=pending.rev, tool=pending.tool,
                          reserve=pending.reserve, consume=pending.consume,
                          state=ev.ST_REVOKED, reason=ev.R_REVOKED,
                          detail="unconfirmed revision revoked before booking")
            self.entries[key] = entry
            self.history.append(entry)
            self.pending.pop(key, None)
            self._emit({"kind": "decision", "entry": entry.to_dict()})
            return {"status": ev.ST_REVOKED, "key": key,
                    "released": 0, "consumed_kept": 0,
                    "detail": "unconfirmed revision discarded"}

        entry = self.entries.get(key)
        if entry is None or entry.state == ev.ST_REJECTED:
            return {"status": ev.ST_REJECTED, "key": key,
                    "reason": ev.R_UNKNOWN_REV,
                    "detail": "nothing to revoke for this call"}
        if entry.state == ev.ST_REVOKED and entry.outstanding == 0:
            return {"status": ev.ST_REVOKED, "key": key,
                    "released": 0, "consumed_kept": entry.consume,
                    "detail": "already fully released"}

        requested = event.get("release")
        cap = entry.outstanding
        delta = cap if requested is None else min(cap, max(0, requested))
        if delta:
            entry.released += delta
            entry.state = ev.ST_REVOKED
            self._net_global -= delta
            self._net_account[entry.account] -= delta
            self._emit({"kind": "release", "account": entry.account,
                        "call": entry.call, "delta": delta})
        return {"status": ev.ST_REVOKED, "key": key, "released": delta,
                "consumed_kept": entry.consume,
                "detail": ("full outstanding released" if delta == cap
                           else "partial release")}

    # ------------------------------------------------------------------ #
    # Quota adjustments
    # ------------------------------------------------------------------ #
    def set_quota(self, event: dict) -> dict:
        if "pool" in event:
            old = self.global_capacity
            self.global_capacity = event["capacity"]
            self._emit({"kind": "quota", "pool": "global",
                        "capacity": event["capacity"]})
            scope = "global"
        else:
            account = event["account"]
            old = self.account_capacity.get(account, 0)
            self.account_capacity[account] = event["capacity"]
            self._emit({"kind": "quota", "account": account,
                        "capacity": event["capacity"]})
            scope = account
        # Existing bookings are never retroactively erased.
        return {"status": "quota", "scope": scope,
                "old_capacity": old, "new_capacity": event["capacity"]}

    # ------------------------------------------------------------------ #
    # Query port
    # ------------------------------------------------------------------ #
    def query(self, state: str, *, account: Optional[str] = None
              ) -> List[dict]:
        """Unified query port over confirmed/revoked/rejected/incomplete."""
        out: List[dict] = []
        if state == ev.ST_INCOMPLETE:
            for key, p in self.pending.items():
                if p.revoked:
                    continue
                if account is not None and p.account != account:
                    continue
                out.append({"account": p.account, "call": p.call,
                            "rev": p.rev, "tool": p.tool,
                            "reserve": p.reserve, "consume": p.consume,
                            "revoked": p.revoked})
            return sorted(out, key=lambda d: (d["account"], d["call"]))

        for entry in self.history:
            if entry.state != state:
                continue
            if account is not None and entry.account != account:
                continue
            out.append(entry.to_dict())
        return sorted(out, key=lambda d: (d["account"], d["call"], d["rev"]))

    def totals(self) -> dict:
        # Only entries that were actually booked at some point contribute to
        # gross consumption; pre-confirm revocations and rejections never did.
        booked_states = (ev.ST_CONFIRMED, ev.ST_REVOKED, ev.ST_SUPERSEDED)
        booked = [e for e in self.history if e.state in booked_states]
        gross_consumed = sum(e.consume for e in booked)
        return {
            "global_capacity": self.global_capacity,
            "global_net_used": self._net_global,
            "global_free": max(0, self.global_capacity - self._net_global),
            "gross_consumed": gross_consumed,
            "total_released": sum(e.released for e in booked),
            "accounts": dict(sorted(self._net_account.items())),
            "account_capacity": dict(sorted(self.account_capacity.items())),
            "counts": {
                ev.ST_CONFIRMED: len(self.query(ev.ST_CONFIRMED)),
                ev.ST_REVOKED: len(self.query(ev.ST_REVOKED)),
                ev.ST_REJECTED: len(self.query(ev.ST_REJECTED)),
                ev.ST_INCOMPLETE: len(self.query(ev.ST_INCOMPLETE)),
                ev.ST_SUPERSEDED: len(self.query(ev.ST_SUPERSEDED)),
            },
        }

    def snapshot_state(self) -> dict:
        """Everything needed to restore pending/ledger state off disk."""
        return {
            "global_capacity": self.global_capacity,
            "account_capacity": self.account_capacity,
            # Authoritative live usage maintained incrementally.  These cannot
            # be recomputed by summing history entries, because a re-booked
            # call keeps both its superseded and its current revision there.
            "net_global": self._net_global,
            "net_account": dict(self._net_account),
            "pending": [
                {"account": p.account, "call": p.call, "rev": p.rev,
                 "tool": p.tool, "reserve": p.reserve,
                 "consume": p.consume, "revoked": p.revoked}
                for p in self.pending.values()
            ],
            # Full immutable history, including superseded revisions.
            "history": [e.to_dict() for e in self.history],
        }

    def restore_state(self, state: dict) -> None:
        self.global_capacity = state["global_capacity"]
        self.account_capacity = dict(state["account_capacity"])
        self.pending = {}
        for p in state["pending"]:
            key = (p["account"], p["call"])
            self.pending[key] = _Pending(**p)
        self.entries = {}
        self.history = []
        self.rejected_log = []
        # Live usage is authoritative and snapshot-persisted; do not derive it
        # from history (re-booked calls hold multiple revisions there).
        self._net_global = state.get("net_global", 0)
        self._net_account = dict(state.get("net_account", {}))
        for raw in state.get("history", state.get("entries", [])):
            entry = Entry(**raw)
            key = (entry.account, entry.call)
            self.history.append(entry)
            # The latest decision per key points at the shared history object.
            self.entries[key] = entry
            if entry.state == ev.ST_REJECTED:
                self.rejected_log.append(entry)


def dump_jsonl(records: Iterable[dict]) -> str:
    """Helper used by the durable journal/test fixtures."""
    return "".join(json.dumps(r, separators=(",", ":")) + "\n"
                   for r in records)
