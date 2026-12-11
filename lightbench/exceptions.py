"""Domain exceptions for the lighting-studio offline rehearsal bench.

Everything here is processed locally: tool names are simulated playbacks and
never trigger external calls.
"""


class LightBenchError(Exception):
    """Base class for every error raised by the package."""


class ParseError(LightBenchError):
    """A completed JSON frame is syntactically invalid.

    ``offset`` is the absolute byte offset (inside the whole logical stream)
    of the byte at which the parse failure was detected, identical regardless
    of how the stream was chunked.
    """

    def __init__(self, message: str, offset: int):
        super().__init__(f"{message} at byte {offset}")
        self.offset = offset
        self.message = message


class TruncatedStream(LightBenchError):
    """The stream ended in the middle of a JSON frame (a half frame).

    ``consumed`` counts the bytes that had already been consumed before the
    cut; the partial frame itself stays in the parser buffer so resuming
    after a checkpoint re-evaluates it without losing or duplicating work.
    """

    def __init__(self, consumed: int):
        super().__init__(f"truncated frame after {consumed} bytes")
        self.consumed = consumed


class EventError(LightBenchError):
    """A syntactically valid JSON frame is not a legal bench event."""


class CheckpointError(LightBenchError):
    """A checkpoint/resume operation could not be completed."""
