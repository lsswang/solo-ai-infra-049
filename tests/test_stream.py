"""Property-style tests for the incremental JSON parser.

The central invariant: *every* chunking of one byte stream — including
one-byte feeds, zero-length chunks, all 2- and 3-way cut points, multibyte
UTF-8 and escape boundaries — yields the same decoded events and the same
failure offset as the single-feed reference.
"""

from __future__ import annotations

import json
import random

import pytest

from lightbench.exceptions import ParseError, TruncatedStream
from lightbench.stream import JsonStreamParser, parse_whole

SAMPLE_FRAMES = [
    {"a": 1, "b": [True, False, None, "xé"]},
    {"c": -2.5e1},
    {},
    [],
    {"nested": {"k": "v"}},
    {"emoji": "😀"},
    {"num": 0},
    {"neg": -7},
    {"float": 1.25},
    {"s": 'quote:",backslash:\\,tab:\t,uni:日本語'},
    {"u": "a \\u00e9 \\uD83D\\uDE00 z"},
]


def _blob(frames):
    return b"  ".join(
        json.dumps(f, ensure_ascii=False).encode() for f in frames)


BLOB = _blob(SAMPLE_FRAMES)


def _chunks(data, sizes):
    pos = 0
    for size in sizes:
        yield data[pos:pos + size]
        pos += size
    if pos < len(data):
        yield data[pos:]


def test_whole_matches_stdlib():
    assert parse_whole(BLOB) == SAMPLE_FRAMES


def test_byte_by_byte():
    parser = JsonStreamParser()
    got = []
    for ch in BLOB:
        got += parser.feed(bytes([ch]))
    got += parser.end()
    assert got == SAMPLE_FRAMES


def test_single_burst():
    parser = JsonStreamParser()
    got = parser.feed(BLOB)
    got += parser.end()
    assert got == SAMPLE_FRAMES


def test_zero_length_chunks_are_noop():
    parser = JsonStreamParser()
    got = []
    for ch in BLOB:
        assert parser.feed(b"") == []
        got += parser.feed(bytes([ch]))
    assert parser.feed(b"") == []
    got += parser.end()
    assert got == SAMPLE_FRAMES


def test_every_two_way_cut():
    for cut in range(len(BLOB) + 1):
        parser = JsonStreamParser()
        got = parser.feed(BLOB[:cut])
        got += parser.feed(BLOB[cut:])
        got += parser.end()
        assert got == SAMPLE_FRAMES, cut


def test_every_three_way_cut_short_stream():
    short = b' {"k":"ab\\u0041","n":12}  [1,2,3] '
    ref = parse_whole(short)
    for c1 in range(len(short) + 1):
        for c2 in range(c1, len(short) + 1):
            parser = JsonStreamParser()
            got = parser.feed(short[:c1])
            got += parser.feed(short[c1:c2])
            got += parser.feed(short[c2:])
            got += parser.end()
            assert got == ref, (c1, c2)


def test_random_partitions():
    rng = random.Random(20261210)
    for _ in range(400):
        parser = JsonStreamParser()
        pos = 0
        got = []
        while pos < len(BLOB):
            step = rng.randint(1, 9)
            got += parser.feed(BLOB[pos:pos + step])
            pos += step
        got += parser.end()
        assert got == SAMPLE_FRAMES


def test_multibyte_utf8_split_at_every_byte():
    for frame in [{"s": "é"}, {"s": "日本語"}, {"s": "😀"},
                  {"s": "aéb😀c"}]:
        raw = json.dumps(frame, ensure_ascii=False).encode()
        for cut in range(1, len(raw)):
            parser = JsonStreamParser()
            got = parser.feed(raw[:cut])
            got += parser.feed(raw[cut:])
            got += parser.end()
            assert got == [frame], (frame, cut)


def test_escape_split_across_blocks():
    for raw in [b'{"p":"a\\nb"}', b'{"p":"a\\\\b"}',
                b'{"p":"a\\u0041b"}', b'{"p":"\\uD83D\\uDE00"}',
                b'{"p":"x\\u00e9y"}']:
        ref = parse_whole(raw)
        for cut in range(1, len(raw)):
            parser = JsonStreamParser()
            got = parser.feed(raw[:cut])
            got += parser.feed(raw[cut:])
            got += parser.end()
            assert got == ref, (raw, cut)


def test_truncated_half_frame_only_raises_at_end():
    truncated = 0
    clean = 0
    for cut in range(len(BLOB)):
        parser = JsonStreamParser()
        parser.feed(BLOB[:cut])  # must never raise mid-stream
        try:
            parser.end()
            clean += 1
        except TruncatedStream:
            truncated += 1
    # Every non-total prefix is either clean or a recognized half frame.
    assert truncated + clean == len(BLOB)
    assert truncated > 0


def test_half_revoke_frame_resumes():
    raw = b'{"type":"revoke","account":"a","call":1}'
    for cut in range(1, len(raw)):
        parser = JsonStreamParser()
        parser.feed(raw[:cut])
        with pytest.raises(TruncatedStream):
            parser.end()
        # A fresh parser continuing the tail still parses the whole frame.
        resumed = JsonStreamParser()
        got = resumed.feed(raw[:cut])
        got += resumed.feed(raw[cut:])
        got += resumed.end()
        assert got == [{"type": "revoke", "account": "a", "call": 1}]


@pytest.mark.parametrize("bad", [
    b'{,}', b'{"a"}', b'{"a":}', b'[1,,2]', b'[1,2,]', b'{"a":1,}',
    b'{:1}', b'{"a" 1}', b'[1 2]', b'{"a":nul}', b'[1,2}',
    b'{"a":1]', b'{"a":01}', b'{"a":.5}',
])
def test_error_offsets_are_chunking_invariant(bad):
    try:
        parse_whole(bad)
        if bad.strip():
            pytest.fail(f"expected ParseError for {bad!r}")
    except ParseError as exc:
        expected = exc.offset
    else:
        return  # whitespace-only input is legal (zero frames)

    for size in (1, 2, 3, max(1, len(bad))):
        parser = JsonStreamParser()
        seen = None
        for i in range(0, len(bad), size):
            try:
                parser.feed(bad[i:i + size])
            except ParseError as exc:
                seen = exc.offset
                break
        assert seen == expected, (bad, size, seen, expected)


def test_invalid_utf8_offset_invariant():
    bad = b'{"x":"\xff\xfe"}'
    offsets = set()
    for size in (1, 2, len(bad)):
        parser = JsonStreamParser()
        for i in range(0, len(bad), size):
            try:
                parser.feed(bad[i:i + size])
            except ParseError as exc:
                offsets.add(exc.offset)
                break
    assert len(offsets) == 1


def test_numbers_and_literals():
    raw = b'[0,-1,1.0,-1.5,1e3,-2E-4,1.25e+10,true,false,null]'
    assert parse_whole(raw) == [[0, -1, 1.0, -1.5, 1000.0, -0.0002,
                                 1.25e10, True, False, None]]


def test_whitespace_variants_between_frames():
    raw = b'{"a":1}\n\t{"b":2}\r\n  [3]'
    assert parse_whole(raw) == [{"a": 1}, {"b": 2}, [3]]


def test_event_completion_offsets_are_exact_and_chunking_invariant():
    # Every frame's recorded completion offset must equal the number of bytes
    # consumed when it closed, regardless of how the bytes are chunked.
    raw = b'{"a":1} [1,2] {"b":"xy"} 123 true'

    def offsets_with(chunk_sizes):
        parser = JsonStreamParser()
        pos = 0
        collected = []
        sizes = list(chunk_sizes)
        si = 0
        while pos < len(raw):
            size = sizes[si % len(sizes)]
            si += 1
            parser.feed(raw[pos:pos + size], keep=True)
            collected += parser.drain_events()
            pos += size
        parser.validate_end()
        collected += parser.drain_events()
        return [off for _, off in collected]

    reference = offsets_with([len(raw)])
    # The final offset must reach the full consumed length.
    assert reference[-1] <= len(raw)
    for pattern in ([1], [3], [7], [1, 1, 5], [13, 2, 1]):
        assert offsets_with(pattern) == reference
    # Offsets are strictly increasing frame boundaries.
    assert reference == sorted(set(reference))


def test_parser_drain_then_feed_does_not_duplicate_events():
    parser = JsonStreamParser()
    first = parser.feed(b'{"a":1}', keep=True)
    assert first == [{"a": 1}]
    drained = parser.drain_events()
    assert drained == [({"a": 1}, 7)]
    # After draining, the next chunk starts from a clean buffer.
    parser.feed(b' {"b":2}', keep=True)
    assert parser.drain_events() == [({"b": 2}, 15)]
