"""Byte-oriented incremental JSON parser.

The parser is a pure continuation state machine: feeding ``data`` one byte at
a time, feeding it in one giant burst, or cutting it at *every* possible
position produces identical events and identical failure offsets.  It is
designed against the hostile chunking cases called out in the spec:

* zero-length chunks (no state change, no phantom events);
* multi-byte UTF-8 sequences split mid-codepoint;
* backslash and ``\\uXXXX`` escapes split across chunks (incl. surrogate pairs);
* bursts of large frames;
* half frames left behind when the stream drops.

Top-level frames are concatenated JSON values (NDJSON style); whitespace
between frames is tolerated.
"""

from __future__ import annotations

import re
from typing import Any, List

from .exceptions import ParseError, TruncatedStream

# Parser states.
P_VALUE = 0
P_STRING = 1
P_ESCAPE = 2
P_UNICODE = 3
P_NUMBER = 4
P_LITERAL = 5

_WS = frozenset(b" \t\n\r")
_NUMBER_BODY = frozenset(b"0123456789.eE+-")
_NUMBER_RE = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?\Z")
_HEX = frozenset(b"0123456789abcdefABCDEF")
_LITERALS = ((b"true", True), (b"false", False), (b"null", None))
_ESCAPE_MAP = {
    ord('"'): b'"',
    ord('\\'): b'\\',
    ord('/'): b'/',
    ord('b'): b'\b',
    ord('f'): b'\f',
    ord('n'): b'\n',
    ord('r'): b'\r',
    ord('t'): b'\t',
}

# Frame kinds.
_F_OBJECT = 0
_F_ARRAY = 1


class JsonStreamParser:
    """Consume a JSON event stream incrementally, frame by frame."""

    __slots__ = (
        "events", "event_offsets", "state", "stack", "buf", "abs_offset",
        "utf_need", "u_digits", "high_surrogate",
        "lit_expected", "lit_value", "lit_matched", "num_start",
    )

    def __init__(self) -> None:
        self.events: List[Any] = []
        # Absolute byte offset at which each event in ``events`` completed.
        # Tracked separately because several frames may finish inside one
        # feed() call, all sharing that call's end-of-chunk offset otherwise.
        self.event_offsets: List[int] = []
        self.state = P_VALUE
        # Each frame: [kind, container, pending_key, phase]
        # phase for objects: 1=need key, 2=need colon/value, 3=need comma/close
        # phase for arrays:  1=need value, 2=need comma/close
        self.stack: List[list] = []
        self.buf = bytearray()
        self.abs_offset = 0
        # Multi-byte UTF-8 continuation bytes still expected inside a string.
        self.utf_need = 0
        # Hex digits accumulated for a \uXXXX escape.
        self.u_digits: List[int] = []
        self.high_surrogate: int | None = None
        self.lit_expected = b""
        self.lit_value = None
        self.lit_matched = 0
        self.num_start = 0

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def feed(self, data: bytes, *, keep: bool = False) -> List[Any]:
        """Consume one chunk; return the fully decoded frames it completed.

        By default completed frames are returned and cleared.  Pass
        ``keep=True`` to retain them (with exact offsets) for
        :meth:`drain_events`, as the streaming engine does.
        """
        completed = self.events
        offset = self.abs_offset
        state = self.state
        buf = self.buf
        utf_need = self.utf_need

        i = 0
        n = len(data)
        while i < n:
            b = data[i]
            offset += 1
            # Re-bind every iteration: helper methods may replace self.buf
            # (new string/number) so a cached alias must not go stale.
            buf = self.buf

            if state == P_STRING:
                if utf_need:
                    if b < 0x80 or b > 0xBF:
                        self._persist(offset, state, utf_need)
                        raise ParseError("invalid UTF-8 continuation byte",
                                         offset - 1)
                    buf.append(b)
                    utf_need -= 1
                    self.utf_need = utf_need
                    i += 1
                    continue
                if b == 0x22:  # closing quote
                    self._persist(offset, state, utf_need)
                    self._finish_string()
                    state = self.state
                    utf_need = self.utf_need
                    i += 1
                    continue
                if b == 0x5C:  # backslash
                    state = P_ESCAPE
                    self.state = state
                    i += 1
                    continue
                if b < 0x20:
                    self._persist(offset, state, utf_need)
                    raise ParseError("unescaped control character in string",
                                     offset - 1)
                buf.append(b)
                if b >= 0xF0:
                    if b > 0xF4:
                        self._persist(offset, state, utf_need)
                        raise ParseError("invalid UTF-8 lead byte",
                                         offset - 1)
                    utf_need = 3
                elif b >= 0xE0:
                    utf_need = 2
                elif b >= 0xC0:
                    utf_need = 1
                elif b >= 0x80:
                    # Stray continuation byte without a lead.
                    self._persist(offset, state, utf_need)
                    raise ParseError("invalid UTF-8 lead byte", offset - 1)
                self.utf_need = utf_need
                i += 1
                continue

            if state == P_ESCAPE:
                mapped = _ESCAPE_MAP.get(b)
                if mapped is not None:
                    # A high surrogate demands a following \uXXXX escape;
                    # any other escape character is malformed.
                    if self.high_surrogate is not None and b != ord('u'):
                        self._persist(offset, state, utf_need)
                        raise ParseError(
                            "expected \\u low surrogate escape", offset - 1)
                    buf.extend(mapped)
                    state = P_STRING
                    self.state = state
                    i += 1
                    continue
                if b == ord('u'):
                    self.u_digits = []
                    state = P_UNICODE
                    self.state = state
                    i += 1
                    continue
                self._persist(offset, state, utf_need)
                raise ParseError(f"invalid escape \\{chr(b)}", offset - 1)

            if state == P_UNICODE:
                if b not in _HEX:
                    self._persist(offset, state, utf_need)
                    raise ParseError("invalid \\u hex digit", offset - 1)
                self.u_digits.append(b)
                if len(self.u_digits) == 4:
                    self._persist(offset, state, utf_need)
                    self._finish_unicode()
                    state = self.state
                    utf_need = self.utf_need
                i += 1
                continue

            if state == P_NUMBER:
                if b in _NUMBER_BODY:
                    self.buf.append(b)
                    i += 1
                    continue
                # Delimiter: finalize the number without consuming this byte,
                # then reprocess it as structural input.  Roll back the offset
                # increment performed at the top of the loop in both the
                # instance state and the local loop variable.
                offset -= 1
                self._persist(offset, state, utf_need)
                self._finish_number()
                state = P_VALUE
                self.state = state
                continue

            if state == P_LITERAL:
                expected = self.lit_expected
                matched = self.lit_matched
                if b != expected[matched]:
                    self._persist(offset, state, utf_need)
                    raise ParseError("invalid literal", offset - 1)
                matched += 1
                self.lit_matched = matched
                if matched == len(expected):
                    self.abs_offset = offset
                    self._value_done(self.lit_value)
                    state = P_VALUE
                    self.state = state
                i += 1
                continue

            # P_VALUE: whitespace and structural handling.
            if b in _WS:
                i += 1
                continue
            # Always read the live stack: opening a frame inside _start_value
            # may have pushed onto it since this loop iteration began.
            stack = self.stack
            if stack:
                frame = stack[-1]
                kind = frame[0]
                if kind == _F_OBJECT:
                    container = frame[1]
                    phase = frame[3]
                    # Object phases:
                    #   1 = expecting key
                    #   2 = key seen, expecting ':'
                    #   4 = ':' seen, expecting value
                    #   3 = value done, expecting ',' or '}'
                    if b == ord('}'):
                        if frame[2] is not None or phase in (2, 4):
                            self._persist(offset, state, utf_need)
                            raise ParseError("expected object value",
                                             offset - 1)
                        if phase == 1 and container:
                            self._persist(offset, state, utf_need)
                            raise ParseError("trailing comma in object",
                                             offset - 1)
                        stack.pop()
                        self.abs_offset = offset
                        self._value_done(container)
                        i += 1
                        continue
                    if b == ord(','):
                        if phase != 3:
                            self._persist(offset, state, utf_need)
                            raise ParseError("unexpected ',' in object",
                                             offset - 1)
                        frame[3] = 1
                        i += 1
                        continue
                    if b == ord(':'):
                        if phase != 2 or frame[2] is None:
                            self._persist(offset, state, utf_need)
                            raise ParseError("unexpected ':' in object",
                                             offset - 1)
                        frame[3] = 4
                        i += 1
                        continue
                    if phase == 3:
                        self._persist(offset, state, utf_need)
                        raise ParseError("missing comma between pairs",
                                         offset - 1)
                    if phase == 2:
                        self._persist(offset, state, utf_need)
                        raise ParseError("expected ':' after object key",
                                         offset - 1)
                    # Start a value: either a key string (phase 1) or value.
                    self._start_value(b, offset)
                    state = self.state
                    i += 1
                    continue

                # array frame
                container = frame[1]
                phase = frame[3]
                if b == ord(']'):
                    if phase == 1 and container:
                        self._persist(offset, state, utf_need)
                        raise ParseError("trailing comma in array",
                                         offset - 1)
                    stack.pop()
                    self.abs_offset = offset
                    self._value_done(container)
                    i += 1
                    continue
                if b == ord(','):
                    if phase != 2:
                        self._persist(offset, state, utf_need)
                        raise ParseError("unexpected ',' in array",
                                         offset - 1)
                    frame[3] = 1
                    i += 1
                    continue
                if phase == 2:
                    self._persist(offset, state, utf_need)
                    raise ParseError("missing comma between elements",
                                     offset - 1)
                self._start_value(b, offset)
                state = self.state
                i += 1
                continue

            # Root value.
            self._start_value(b, offset)
            state = self.state
            i += 1

        self._persist(offset, state, utf_need)
        if completed:
            out = completed[:]
            if not keep:
                completed.clear()
                self.event_offsets.clear()
            return out
        return []

    def drain_events(self) -> List[tuple]:
        """Return and clear ``(value, completion_offset)`` for finished frames.

        Unlike :meth:`feed`, the offset here is the exact byte at which each
        frame closed, even when several frames complete in one chunk.
        """
        if not self.events:
            return []
        paired = list(zip(self.events, self.event_offsets))
        self.events.clear()
        self.event_offsets.clear()
        return paired

    def validate_end(self) -> None:
        """Check for an unfinished frame without draining completed events."""
        if self.state == P_NUMBER:
            text = bytes(self.buf).decode("ascii")
            if _NUMBER_RE.match(text):
                self._finish_number()
            else:
                raise TruncatedStream(self.abs_offset)
        if self.state != P_VALUE or self.stack or self.utf_need or \
                self.high_surrogate is not None:
            raise TruncatedStream(self.abs_offset)

    def end(self) -> List[Any]:
        """Signal end of stream; raise on an unfinished frame.

        Validates termination, then drains and returns the remaining decoded
        values (clearing the buffer).  Code needing per-frame offsets should
        call :meth:`drain_events` *before* this method.
        """
        self.validate_end()
        return [value for value, _ in self.drain_events()]

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _persist(self, offset: int, state: int, utf_need: int) -> None:
        self.abs_offset = offset
        self.state = state
        self.utf_need = utf_need

    def _start_value(self, b: int, offset: int) -> None:
        if b == ord('{'):
            self.stack.append([_F_OBJECT, {}, None, 1])
            self.state = P_VALUE
        elif b == ord('['):
            self.stack.append([_F_ARRAY, [], None, 1])
            self.state = P_VALUE
        elif b == ord('"'):
            self.buf = bytearray()
            # Fresh string: no pending continuation bytes or surrogate.
            self.utf_need = 0
            self.high_surrogate = None
            self.state = P_STRING
        elif b == ord('-') or 0x30 <= b <= 0x39:
            # All number characters (including the leading sign/digit) are
            # consumed uniformly by the P_NUMBER loop.
            self.buf = bytearray()
            self.num_start = offset - 1
            self.state = P_NUMBER
            return self._feed_number_byte(b, offset)
        elif b == ord('t') or b == ord('f') or b == ord('n'):
            for raw, value in _LITERALS:
                if raw[0] == b:
                    self.lit_expected = raw
                    self.lit_value = value
                    self.lit_matched = 1
                    self.state = P_LITERAL
                    return
            raise ParseError("invalid literal", offset - 1)
        else:
            raise ParseError(f"unexpected byte {chr(b)!r}", offset - 1)
    def _feed_number_byte(self, b: int, offset: int) -> None:
        if b not in _NUMBER_BODY:
            raise ParseError(f"unexpected byte {chr(b)!r}", offset - 1)
        self.buf.append(b)

    def _finish_string(self) -> None:
        try:
            text = bytes(self.buf).decode("utf-8")
        except UnicodeDecodeError:
            raise ParseError("invalid UTF-8 in string", self.abs_offset)
        self.buf = bytearray()
        self.utf_need = 0
        stack = self.stack
        if stack:
            frame = stack[-1]
            # Only a string closing while an object frame is expecting its
            # next key is treated as a key; array elements and object values
            # fall through to _value_done.
            if frame[0] == _F_OBJECT and frame[3] == 1 and frame[2] is None:
                frame[2] = text
                frame[3] = 2
                self.state = P_VALUE
                return
        self._value_done(text)
        self.state = P_VALUE
    def _finish_unicode(self) -> None:
        digits = self.u_digits
        cp = 0
        for d in digits:
            cp = cp * 16 + (d - 0x30 if d <= 0x39 else
                            (d - 0x57 if d >= 0x61 else d - 0x37))
        self.u_digits = []
        high = self.high_surrogate
        if high is not None:
            if not 0xDC00 <= cp <= 0xDFFF:
                raise ParseError("expected low surrogate", self.abs_offset)
            cp = 0x10000 + ((high - 0xD800) << 10) + (cp - 0xDC00)
            self.high_surrogate = None
            self.buf.extend(chr(cp).encode("utf-8"))
            self.state = P_STRING
            return
        if 0xD800 <= cp <= 0xDBFF:
            self.high_surrogate = cp
            self.state = P_STRING
            return
        if 0xDC00 <= cp <= 0xDFFF:
            raise ParseError("unexpected low surrogate", self.abs_offset)
        self.buf.extend(chr(cp).encode("utf-8"))
        self.state = P_STRING

    def _finish_number(self) -> None:
        text = bytes(self.buf).decode("ascii")
        if not _NUMBER_RE.match(text):
            raise ParseError(f"invalid number {text!r}", self.num_start)
        value = int(text) if "." not in text and "e" not in text and \
            "E" not in text else float(text)
        self.buf = bytearray()
        self._value_done(value)
        self.state = P_VALUE

    def _value_done(self, value: Any) -> None:
        stack = self.stack
        if not stack:
            self.events.append(value)
            # abs_offset counts consumed bytes (1-based), which is exactly the
            # resume position immediately after this complete frame.
            self.event_offsets.append(self.abs_offset)
            return
        kind, container, key, phase = stack[-1]
        if kind == _F_OBJECT:
            if key is None or phase != 4:
                raise ParseError("object value without key", self.abs_offset)
            container[key] = value
            stack[-1][2] = None
            stack[-1][3] = 3
        else:
            if phase != 1:
                raise ParseError("array element out of order", self.abs_offset)
            container.append(value)
            stack[-1][3] = 2


def parse_whole(data: bytes) -> List[Any]:
    """Reference path: parse a complete byte string in a single feed.

    Chunked parsing must match this exactly (events *and* failure offsets).
    """
    parser = JsonStreamParser()
    parser.feed(data, keep=True)
    parser.validate_end()
    return [value for value, _ in parser.drain_events()]
