"""End-to-end demo on the command line.

Pipes a small interleaved, locally-constructed event stream through the
engine under single-byte feeding, prints previews as they become available,
drops the connection mid-stream, resumes from the checkpoint, and then shows
the unified query port and final mount totals.  No external calls are made.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lightbench import events as ev
from lightbench.checkpoint import CheckpointStore
from lightbench.engine import Engine, SPARSE
from lightbench.ledger import Ledger


def frame(event: dict) -> bytes:
    return json.dumps(event, separators=(",", ":")).encode("utf-8")


def main() -> None:
    events = [
        {"type": "quota", "pool": "global", "capacity": 12},
        {"type": "quota", "account": "a", "capacity": 10},
        {"type": "quota", "account": "b", "capacity": 10},
        {"type": "tool", "account": "a", "call": 1, "rev": 1,
         "tool": "reserve_mount", "reserve": 5, "consume": 3},
        {"type": "tool", "account": "b", "call": 1, "rev": 1,
         "tool": "reserve_mount", "reserve": 4, "consume": 2},
        {"type": "confirm", "account": "a", "call": 1, "rev": 1},
        {"type": "confirm", "account": "b", "call": 1, "rev": 1},
        {"type": "revoke", "account": "a", "call": 1, "release": 2},
        # An over-limit reservation that must be rejected with a reason.
        {"type": "tool", "account": "a", "call": 2, "rev": 1,
         "tool": "reserve_mount", "reserve": 9, "consume": 1},
        {"type": "confirm", "account": "a", "call": 2, "rev": 1},
        # An unconfirmed tail revision.
        {"type": "tool", "account": "b", "call": 2, "rev": 1,
         "tool": "reserve_mount", "reserve": 1, "consume": 1},
    ]
    stream = b" ".join(frame(e) for e in events)

    directory = tempfile.mkdtemp(prefix="lightbench-demo-")
    store = CheckpointStore(directory)
    previews = []
    engine = Engine(Ledger(), store=store, policy=SPARSE,
                    snapshot_every=3,
                    on_preview=lambda p: previews.append(p))

    # Simulate a connection drop two thirds of the way through the bytes.
    cut = (len(stream) * 2) // 3
    for ch in stream[:cut]:
        engine.feed(bytes([ch]))
    print(f"dropped after {cut} bytes; previews already visible:",
          len(previews))

    resumed = Engine.resume(stream, store, cut_offset=len(stream),
                            policy=SPARSE, snapshot_every=3)
    print(f"resumed; re-read {resumed.stats.bytes_reread_on_resume} bytes "
          f"from checkpoint offset {resumed.resume_from_offset}")

    ledger = resumed.ledger
    print("\n-- confirmed --")
    print(json.dumps(ledger.query(ev.ST_CONFIRMED), ensure_ascii=False))
    print("-- revoked --")
    print(json.dumps(ledger.query(ev.ST_REVOKED), ensure_ascii=False))
    print("-- rejected --")
    for entry in ledger.query(ev.ST_REJECTED):
        print(f"  {entry['account']}/call{entry['call']}: "
              f"{entry['reason']} — {entry['detail']}")
    print("-- incomplete --")
    print(json.dumps(ledger.query(ev.ST_INCOMPLETE), ensure_ascii=False))
    print("\ntotals:", json.dumps(ledger.totals(), ensure_ascii=False))
    print("\ncheckpoint directory:", directory)


if __name__ == "__main__":
    main()
