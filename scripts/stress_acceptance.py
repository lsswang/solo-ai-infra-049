"""Acceptance harness for the three hard requirements.

Runs the 30,500-event interleaved workload (at most 400 in-flight calls) under
four feeding regimes — two single-byte rounds and two burst rounds — and
reports per-round parse+account wall time, process peak memory, first-preview
latency and checkpoint re-read bytes.  Every round is cross-checked against
the uninterrupted whole-stream reference: identical event outcomes, ledger
totals and resume convergence.

Hard gates (the spec requires all three):
  1. parse+account per round <= 18 s;
  2. process peak RSS             <= 84 MiB;
  3. every chunking/resume result == whole-stream reference.
"""

from __future__ import annotations

import argparse
import gc
import os
import resource
import sys
import tempfile
import time
from typing import List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lightbench.checkpoint import CheckpointStore
from lightbench.engine import DENSE, SPARSE, Engine
from lightbench.ledger import Ledger
from lightbench.stress import StressGenerator

TIME_BUDGET_S = 18.0
MEMORY_BUDGET_MIB = 84.0
BYTES_PER_MIB = 1024 * 1024


def peak_rss_mib() -> float:
    # ru_maxrss is KiB on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_reference(data: bytes) -> dict:
    engine = Engine(Ledger())
    engine.feed(data)
    engine.finish()
    return engine.totals()


def run_round(data: bytes, *, bytewise: bool, round_idx: int) -> dict:
    gc.collect()
    previews: list = []
    store_dir = tempfile.mkdtemp(prefix=f"lb-cp-{round_idx}-")
    store = CheckpointStore(store_dir, fsync=False)
    # Both regimes use boundary snapshots.  The byte-wise rounds space them
    # sparsely (fewer writes, more re-read after a drop); the burst rounds
    # snapshot densely (more writes, minimal re-read) to exercise both ends
    # of the checkpoint placement trade-off.
    snapshot_every = 256 if bytewise else 16
    engine = Engine(Ledger(), store=store,
                    policy=SPARSE,
                    snapshot_every=snapshot_every,
                    on_preview=lambda p: previews.append(p))

    first_preview_at = None
    start = time.perf_counter()
    if bytewise:
        # One byte per feed call: the most adversarial chunking.
        feed = engine.parser.feed
        drain = engine.parser.drain_events
        keep = True
        offset = 0
        n = len(data)
        handle = engine._handle
        while offset < n:
            feed(data[offset:offset + 1], keep=keep)
            for frame, frame_off in drain():
                engine.stats.frames_seen += 1
                handle(frame, frame_off)
                if first_preview_at is None and \
                        engine.stats.first_preview_offset is not None:
                    first_preview_at = engine.stats.first_preview_offset
            offset += 1
        engine.parser.validate_end()
        for frame, frame_off in drain():
            engine.stats.frames_seen += 1
            handle(frame, frame_off)
    else:
        # Burst: a small number of large chunks.
        step = max(1, len(data) // 24)
        pos = 0
        while pos < len(data):
            engine.feed(data[pos:pos + step])
            if first_preview_at is None and \
                    engine.stats.first_preview_offset is not None:
                first_preview_at = engine.stats.first_preview_offset
            pos += step
        engine.finish()
    elapsed = time.perf_counter() - start

    totals = engine.totals()
    return {
        "bytewise": bytewise,
        "elapsed_s": elapsed,
        "peak_rss_mib": peak_rss_mib(),
        "first_preview_offset": first_preview_at,
        "reread_bytes": engine.stats.bytes_reread_on_resume,
        "checkpoints": engine.stats.checkpoints,
        "snapshot_every": snapshot_every,
        "store_bytes": store.stats()["total_bytes_written"],
        "totals": totals,
        "store": store,
        "data": data,
    }


def verify_resume(round_result: dict, reference: dict) -> dict:
    data = round_result["data"]
    store = round_result["store"]
    cut = len(data)
    resumed = Engine.resume(
        data, store, cut_offset=cut, policy=SPARSE,
        snapshot_every=round_result["snapshot_every"])
    match = resumed.totals() == reference
    return {
        "match": match,
        "reread_bytes": resumed.stats.bytes_reread_on_resume,
        "resume_offset": resumed.resume_from_offset,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=int, default=30500)
    parser.add_argument("--inflight", type=int, default=400)
    args = parser.parse_args()

    gen = StressGenerator(total_events=args.events,
                          max_inflight=args.inflight)
    t0 = time.perf_counter()
    data = gen.to_bytes()
    gen_time = time.perf_counter() - t0
    print(f"generated {args.events} events, {len(data):,} bytes "
          f"in {gen_time:.2f}s (not counted in the 18s budget)")

    reference = run_reference(data)
    print("reference totals:",
          {k: reference["counts"][k]
           for k in ("confirmed", "revoked", "rejected", "incomplete",
                     "superseded")},
          "gross_consumed:", reference["gross_consumed"])

    rounds: List[dict] = []
    all_ok = True
    regimes = [(True, "byte-1"), (True, "byte-2"),
               (False, "burst-1"), (False, "burst-2")]
    for idx, (bytewise, label) in enumerate(regimes):
        result = run_round(data, bytewise=bytewise, round_idx=idx)
        resume = verify_resume(result, reference)
        result["resume"] = resume

        ledger_match = result["totals"] == reference
        within_time = result["elapsed_s"] <= TIME_BUDGET_S
        within_mem = result["peak_rss_mib"] <= MEMORY_BUDGET_MIB
        ok = ledger_match and resume["match"] and within_time and within_mem
        all_ok &= ok

        rounds.append(result)
        print(
            f"\n[{label}] {'PASS' if ok else 'FAIL'}\n"
            f"  parse+account   : {result['elapsed_s']:.2f}s "
            f"(budget {TIME_BUDGET_S}s)\n"
            f"  peak RSS        : {result['peak_rss_mib']:.1f} MiB "
            f"(budget {MEMORY_BUDGET_MIB} MiB)\n"
            f"  ledger == ref   : {ledger_match}\n"
            f"  resume == ref   : {resume['match']} "
            f"(re-read {resume['reread_bytes']:,} bytes from offset "
            f"{resume['resume_offset']:,})\n"
            f"  first preview @ : byte {result['first_preview_offset']}\n"
            f"  checkpoints     : {result['checkpoints']} "
            f"({result['store_bytes']:,} bytes written)"
        )

    worst_time = max(r["elapsed_s"] for r in rounds)
    worst_mem = max(r["peak_rss_mib"] for r in rounds)
    print("\n=== summary ===")
    print(f"worst parse+account time : {worst_time:.2f}s "
          f"({'OK' if worst_time <= TIME_BUDGET_S else 'OVER'})")
    print(f"process peak RSS         : {worst_mem:.1f} MiB "
          f"({'OK' if worst_mem <= MEMORY_BUDGET_MIB else 'OVER'})")
    print(f"all consistency gates    : {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
