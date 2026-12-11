"""Lighting-studio offline rehearsal bench.

Local-only processing of constructed JSON tool events: streaming decoding,
instant previews, test-mount accounting and checkpointed resume.  No external
calls are ever made — tool names are simulated playbacks.
"""

from .checkpoint import CheckpointStore
from .engine import DENSE, SPARSE, Engine, run_stream
from .events import (
    CONFIRM, QUOTA, REVOKE, TOOL,
    ST_CONFIRMED, ST_INCOMPLETE, ST_REJECTED, ST_REVOKED, ST_SUPERSEDED,
    validate,
)
from .exceptions import (
    CheckpointError, EventError, LightBenchError, ParseError, TruncatedStream,
)
from .ledger import Entry, Ledger
from .stream import JsonStreamParser, parse_whole

__all__ = [
    "CheckpointStore", "DENSE", "SPARSE", "Engine", "run_stream",
    "CONFIRM", "QUOTA", "REVOKE", "TOOL",
    "ST_CONFIRMED", "ST_INCOMPLETE", "ST_REJECTED", "ST_REVOKED",
    "validate",
    "CheckpointError", "EventError", "LightBenchError",
    "ParseError", "TruncatedStream",
    "Entry", "Ledger",
    "JsonStreamParser", "parse_whole",
]
