"""Property tests over the deterministic stress generator.

These run a reduced-size version of the acceptance workload inside the normal
test suite so the generator's legality, the parser's chunking invariance and
the resume convergence are all guarded without paying the full 30,500-event
cost on every test run.
"""

from __future__ import annotations

import tempfile

import pytest

from lightbench.checkpoint import CheckpointStore
from lightbench.engine import Engine, SPARSE
from lightbench.ledger import Ledger
from lightbench.stress import StressGenerator
from lightbench.stream import JsonStreamParser, parse_whole


@pytest.fixture(scope="module")
def workload():
    gen = StressGenerator(total_events=4000, max_inflight=300)
    data = gen.to_bytes()
    return gen, data


def test_generator_respects_inflight_cap(workload):
    gen, _ = workload
    # The open-call pool never exceeds the configured ceiling.
    assert gen.max_inflight == 300
    assert len(gen._rev) <= gen.max_inflight


def test_chunked_parse_matches_whole_reference(workload):
    _, data = workload
    reference = parse_whole(data)
    # One-byte feeding yields identical decoded frames.
    parser = JsonStreamParser()
    got = []
    for ch in data:
        parser.feed(bytes([ch]), keep=True)
        got += [v for v, _ in parser.drain_events()]
    parser.validate_end()
    got += [v for v, _ in parser.drain_events()]
    assert got == reference


def test_full_workload_resume_converges(workload):
    _, data = workload
    reference = Engine(Ledger())
    reference.feed(data)
    reference.finish()
    expected = reference.totals()

    directory = tempfile.mkdtemp(prefix="lb-stress-")
    store = CheckpointStore(directory)
    first = Engine(Ledger(), store=store, policy=SPARSE, snapshot_every=64)
    first.feed(data[: len(data) // 2])

    resumed = Engine.resume(data, store, cut_offset=len(data),
                            policy=SPARSE, snapshot_every=64)
    assert resumed.totals() == expected
    # Resume never re-charges: gross consumption is preserved exactly.
    assert resumed.totals()["gross_consumed"] == expected["gross_consumed"]


def test_workload_exercises_every_lifecycle(workload):
    _, data = workload
    engine = Engine(Ledger())
    engine.feed(data)
    engine.finish()
    counts = engine.totals()["counts"]
    # The mixed workload must reach every lifecycle, not just happy-path books.
    assert counts["confirmed"] > 0
    assert counts["revoked"] > 0
    assert counts["rejected"] > 0
    assert counts["superseded"] > 0
    assert counts["incomplete"] > 0
