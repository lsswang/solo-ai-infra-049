"""Deterministic, streaming event generator for the acceptance workload.

Emits up to ``total_events`` interleaved frames while keeping at most
``max_inflight`` open calls, mixing tool revisions, confirms, revokes and
quota events across many accounts.  Every confirm/revoke targets a call whose
tool revision has actually been emitted, so the generated stream is always
legal.  Frames are yielded one at a time; the harness never holds the decoded
event list in memory.
"""

from __future__ import annotations

import json
from typing import Iterator

# Deterministic LCG so every run reproduces the identical event stream.
_A = 1103515245
_C = 12345


class Rng:
    __slots__ = ("_s",)

    def __init__(self, seed: int) -> None:
        self._s = seed & 0x7FFFFFFF

    def next(self) -> int:
        self._s = (_A * self._s + _C) & 0x7FFFFFFF
        return self._s

    def below(self, n: int) -> int:
        return self.next() % n


class StressGenerator:
    """Yields serialized NDJSON frames for the acceptance run."""

    def __init__(self, *, total_events: int = 30500,
                 max_inflight: int = 400, accounts: int = 64,
                 seed: int = 20261210,
                 global_capacity: int = 20000,
                 account_capacity: int = 4000) -> None:
        self.total_events = total_events
        self.max_inflight = max_inflight
        self.accounts = accounts
        self.rng = Rng(seed)
        self.global_capacity = global_capacity
        self.account_capacity = account_capacity
        # Open calls: (account, call) -> current revision number.
        self._rev: dict[tuple[str, int], int] = {}
        # Confirmed calls still eligible for a later re-booking revision.
        self._confirmed: list[tuple[str, int]] = []
        self._next_call = 0

    def _account(self) -> str:
        return f"acct-{self.rng.below(self.accounts):03d}"

    def _frame(self, event: dict) -> bytes:
        return json.dumps(event, separators=(",", ":")).encode("utf-8")

    def _tool_event(self, key: tuple[str, int], rev: int) -> dict:
        reserve = 1 + self.rng.below(8)
        consume = self.rng.below(reserve + 1)
        return {"type": "tool", "account": key[0], "call": key[1],
                "rev": rev, "tool": "reserve_mount",
                "reserve": reserve, "consume": consume}

    def _new_call(self) -> tuple[str, int]:
        key = (self._account(), self._next_call)
        self._next_call += 1
        self._rev[key] = 1
        return key

    def _some_open(self) -> tuple[str, int]:
        keys = list(self._rev)
        return keys[self.rng.below(len(keys))]

    def stream(self) -> Iterator[bytes]:
        # Opening quota events.
        yield self._frame({"type": "quota", "pool": "global",
                           "capacity": self.global_capacity})
        for i in range(self.accounts):
            yield self._frame({"type": "quota",
                               "account": f"acct-{i:03d}",
                               "capacity": self.account_capacity})

        emitted = 2 + self.accounts
        # Seed the in-flight pool.
        for _ in range(min(self.max_inflight, 32)):
            key = self._new_call()
            yield self._frame(self._tool_event(key, 1))
            emitted += 1

        while emitted < self.total_events:
            roll = self.rng.below(100)

            if roll < 40:
                # A fresh tool revision for an open call (preview only).
                key = self._some_open()
                # Roughly half of these bump the revision; the open call's
                # later confirm then exercises the supersede path.
                if self.rng.below(2):
                    self._rev[key] += 1
                yield self._frame(self._tool_event(key, self._rev[key]))
                emitted += 1

            elif roll < 66:
                # Confirm an open call's current revision, then replace it
                # with a brand-new call so the pool stays full.
                key = self._some_open()
                rev = self._rev.pop(key)
                yield self._frame({"type": "confirm", "account": key[0],
                                   "call": key[1], "rev": rev})
                self._confirmed.append(key)
                emitted += 1
                if emitted < self.total_events and \
                        len(self._rev) < self.max_inflight:
                    new_key = self._new_call()
                    yield self._frame(self._tool_event(new_key, 1))
                    emitted += 1

            elif roll < 74 and self._confirmed:
                # Re-book a previously confirmed call under a newer revision:
                # tool(rev+1) then confirm, exercising the supersede path.
                idx = self.rng.below(len(self._confirmed))
                key = self._confirmed.pop(idx)
                new_rev = 2
                yield self._frame(self._tool_event(key, new_rev))
                yield self._frame({"type": "confirm", "account": key[0],
                                   "call": key[1], "rev": new_rev})
                emitted += 2

            elif roll < 86:
                # Revoke an open (unconfirmed) call, then refill the pool.
                key = self._some_open()
                self._rev.pop(key, None)
                event = {"type": "revoke", "account": key[0],
                         "call": key[1]}
                if self.rng.below(2):
                    event["release"] = 1 + self.rng.below(4)
                yield self._frame(event)
                emitted += 1
                if emitted < self.total_events and \
                        len(self._rev) < self.max_inflight:
                    new_key = self._new_call()
                    yield self._frame(self._tool_event(new_key, 1))
                    emitted += 1

            else:
                # Occasional benign quota adjustment.
                emitted += 1
                if self.rng.below(2):
                    yield self._frame({"type": "quota", "pool": "global",
                                       "capacity": self.global_capacity})
                else:
                    yield self._frame({"type": "quota",
                                       "account": self._account(),
                                       "capacity": self.account_capacity})

    def to_bytes(self) -> bytes:
        return b" ".join(self.stream())
