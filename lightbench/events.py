"""Event schema for locally-constructed JSON tool events.

Four event kinds interleave on the wire::

    {"type":"tool",    "account":"a1", "call":7, "rev":1,
     "tool":"reserve_mount", "reserve":3, "consume":1}
    {"type":"confirm", "account":"a1", "call":7, "rev":1}
    {"type":"revoke",  "account":"a1", "call":7, "release":2}
    {"type":"quota",   "pool":"global", "capacity":12}
    {"type":"quota",   "account":"a1", "capacity":5}

Requests are strictly isolated by ``(account, call)``: equal call numbers on
different accounts never share a ledger line.
"""

from __future__ import annotations

from typing import Any, Mapping

from .exceptions import EventError

TOOL = "tool"
CONFIRM = "confirm"
REVOKE = "revoke"
QUOTA = "quota"

EVENT_TYPES = frozenset({TOOL, CONFIRM, REVOKE, QUOTA})

# Entry lifecycle states surfaced by the unified query port.
ST_CONFIRMED = "confirmed"
ST_REVOKED = "revoked"
ST_REJECTED = "rejected"
ST_INCOMPLETE = "incomplete"
# Internal lifecycle: an earlier confirmed revision replaced by a newer one.
# Its gross consumption stays booked in history but it leaves the live pool.
ST_SUPERSEDED = "superseded"

# Rejection / audit reasons.
R_STALE_REV = "stale_revision"
R_UNKNOWN_REV = "unknown_revision"
R_REVOKED = "revision_revoked"
R_GLOBAL_FULL = "global_capacity_exceeded"
R_ACCOUNT_FULL = "account_capacity_exceeded"
R_BAD_EVENT = "invalid_event"
R_DUPLICATE = "duplicate_confirm"


def _require_str(obj: Mapping[str, Any], key: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value:
        raise EventError(f"field {key!r} must be a non-empty string")
    return value


def _require_int(obj: Mapping[str, Any], key: str, *, minimum: int = 0) -> int:
    value = obj.get(key)
    # bool is a subclass of int; reject it explicitly.
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise EventError(f"field {key!r} must be an int >= {minimum}")
    return value


def validate(obj: Any) -> dict:
    """Validate one decoded JSON frame and return its normalized event dict.

    Raises :class:`EventError` for schema violations.
    """
    if not isinstance(obj, dict):
        raise EventError("top-level JSON value must be an object")

    etype = obj.get("type")
    if etype not in EVENT_TYPES:
        raise EventError(f"unknown or missing event type: {etype!r}")

    extra = set(obj) - _ALLOWED_FIELDS[etype]
    if extra:
        raise EventError(f"unexpected fields for {etype}: {sorted(extra)}")

    if etype == TOOL:
        return {
            "type": TOOL,
            "account": _require_str(obj, "account"),
            "call": _require_int(obj, "call", minimum=0),
            "rev": _require_int(obj, "rev", minimum=1),
            "tool": _require_str(obj, "tool"),
            "reserve": _require_int(obj, "reserve"),
            "consume": _require_int(obj, "consume"),
        }

    if etype == CONFIRM:
        return {
            "type": CONFIRM,
            "account": _require_str(obj, "account"),
            "call": _require_int(obj, "call", minimum=0),
            "rev": _require_int(obj, "rev", minimum=1),
        }

    if etype == REVOKE:
        event = {
            "type": REVOKE,
            "account": _require_str(obj, "account"),
            "call": _require_int(obj, "call", minimum=0),
        }
        if "release" in obj:
            event["release"] = _require_int(obj, "release")
        return event

    # quota events
    scope = obj.get("pool")
    account = obj.get("account")
    if scope is not None and account is not None:
        raise EventError("quota event targets either pool or account, not both")
    if scope is None and account is None:
        raise EventError("quota event needs 'pool' or 'account'")
    if scope is not None and scope != "global":
        raise EventError(f"unknown pool name: {scope!r}")
    capacity = _require_int(obj, "capacity")
    if scope is not None:
        return {"type": QUOTA, "pool": "global", "capacity": capacity}
    return {"type": QUOTA, "account": _require_str(obj, "account"),
            "capacity": capacity}


_ALLOWED_FIELDS = {
    TOOL: frozenset({"type", "account", "call", "rev", "tool",
                     "reserve", "consume"}),
    CONFIRM: frozenset({"type", "account", "call", "rev"}),
    REVOKE: frozenset({"type", "account", "call", "release"}),
    QUOTA: frozenset({"type", "pool", "account", "capacity"}),
}
